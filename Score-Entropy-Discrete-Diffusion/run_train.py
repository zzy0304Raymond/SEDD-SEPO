import datetime
import os
import os.path
import gc
from itertools import chain

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F

import data
import losses
import sampling
import graph_lib
import noise_lib
import utils
from model import SEDD
from model.ema import ExponentialMovingAverage
from transformers import GPT2TokenizerFast, GPT2LMHeadModel


torch.backends.cudnn.benchmark = True
# torch.autograd.set_detect_anomaly(True)


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)

    # initialize the process group
    dist.init_process_group(
        "nccl", rank=rank, world_size=world_size, timeout=datetime.timedelta(minutes=30)
    )


def cleanup():
    dist.destroy_process_group()


def run_multiprocess(rank, world_size, cfg, port):
    try:
        setup(rank, world_size, port)
        _run(rank, world_size, cfg)
    finally:
        cleanup()


def _run(rank, world_size, cfg):
    torch.cuda.set_device(rank)
    work_dir = cfg.work_dir

    # Create directories for experimental logs
    sample_dir = os.path.join(work_dir, "samples")
    checkpoint_dir = os.path.join(work_dir, "checkpoints")
    checkpoint_meta_dir = os.path.join(work_dir, "checkpoints-meta", "checkpoint.pth")
    if rank == 0:
        utils.makedirs(sample_dir)
        utils.makedirs(checkpoint_dir)
        utils.makedirs(os.path.dirname(checkpoint_meta_dir))

    # logging
    if rank == 0:
        logger = utils.get_logger(os.path.join(work_dir, "logs"))
    def mprint(msg):
        if rank == 0:
            logger.info(msg)

    mprint(work_dir)
    mprint(cfg)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        mprint("Found {} CUDA devices.".format(torch.cuda.device_count()))
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mprint(
                "{} \t Memory: {:.2f}GB".format(
                    props.name, props.total_memory / (1024 ** 3)
                )
            )
    else:
        mprint("WARNING: Using device {}".format(device))
    mprint(f"Found {os.cpu_count()} total number of CPUs.")

    # build token graph
    graph = graph_lib.get_graph(cfg, device)
    
    # build score model
    score_model = SEDD(cfg).to(device)
    score_model = DDP(score_model, device_ids=[rank], static_graph=True, find_unused_parameters=True)

    num_parameters = sum(p.numel() for p in score_model.parameters())
    mprint(f"Number of parameters in the model: {num_parameters}")

    ema = ExponentialMovingAverage(
        score_model.parameters(), decay=cfg.training.ema)
    mprint(score_model)
    mprint(f"EMA: {ema}")

    # build noise
    noise = noise_lib.get_noise(cfg).to(device)
    noise = DDP(noise, device_ids=[rank], static_graph=True)
    sampling_eps = 1e-5


    # build optimization state
    optimizer = losses.get_optimizer(cfg, chain(score_model.parameters(), noise.parameters()))
    mprint(f"Optimizer: {optimizer}")
    scaler = torch.cuda.amp.GradScaler()
    mprint(f"Scaler: {scaler}")
    state = dict(optimizer=optimizer, scaler=scaler, model=score_model, noise=noise, ema=ema, step=0) 


    # ===== 加载HuggingFace预训练权重 =====
    pretrained_path = getattr(cfg, 'pretrained_path', None)
    if pretrained_path:
        ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
        if os.path.exists(ckpt_file):
            mprint(f"Loading pretrained weights from: {ckpt_file}")
            pretrained_weights = torch.load(ckpt_file, map_location=device)
            score_model.module.load_state_dict(pretrained_weights, strict=False)
            mprint("✓ Pretrained weights loaded successfully!")
        else:
            mprint(f"Warning: {ckpt_file} not found!")
    # ===== 加载预训练权重结束 =====


    # load in state
    state = utils.restore_checkpoint(checkpoint_meta_dir, state, device)
    initial_step = int(state['step'])

    
    # # load in tokenizer
    # tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    # # Build data iterators
    # train_ds, eval_ds = data.get_dataloaders(cfg)

    # ===== 修改开始：数据加载部分 =====
    # 检查是否是SFT模式
    sft_mode = getattr(cfg.training, 'sft_mode', False)
    
    if rank == 0:
        if sft_mode:
            logger.info("=" * 50)
            logger.info("SFT MODE ENABLED")
            logger.info("=" * 50)
    
    if sft_mode:
        train_ds, eval_ds, tokenizer = data.get_sft_dataloaders(cfg)
    else:
        train_ds, eval_ds = data.get_dataloaders(cfg)
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    # ===== 修改结束 =====
    
    # mprint(f"Length of datasets: {len(train_ds)}, {len(eval_ds)}")

    train_iter = iter(train_ds)
    eval_iter = iter(eval_ds)

    # Build one-step training and evaluation functions
    optimize_fn = losses.optimization_manager(cfg)
    train_step_fn = losses.get_step_fn(noise, graph, True, optimize_fn, cfg.training.accum)
    eval_step_fn = losses.get_step_fn(noise, graph, False, optimize_fn, cfg.training.accum)


    if cfg.training.snapshot_sampling:
        sampling_shape = (cfg.training.batch_size // (cfg.ngpus * cfg.training.accum), cfg.model.length)
        sampling_fn = sampling.get_sampling_fn(cfg, graph, noise, sampling_shape, sampling_eps, device)

    num_train_steps = cfg.training.n_iters
    mprint(f"Starting training loop at step {initial_step}.")


    while state['step'] < num_train_steps + 1:
        step = state['step']

        # =================================================================
        # 【修改2】获取训练batch - 根据模式获取不同的数据
        # =================================================================
        
        if sft_mode:
            # SFT模式：获取 input_ids 和 loss_mask
            batch_data = next(train_iter)
            batch = batch_data['input_ids'].to(device)
            loss_mask = batch_data['loss_mask'].to(device)
        else:
            # 预训练模式：只获取 input_ids，loss_mask 设为 None
            if cfg.data.train != "text8":
                batch = next(train_iter)['input_ids'].to(device)
            else:
                batch = next(train_iter).to(device)
            loss_mask = None
        
        # =================================================================
        # 【修改3】调用训练步骤 - 传入 loss_mask
        # =================================================================
        
        # 关键修改：将 loss_mask 传入 train_step_fn
        # 如果 loss_mask 是 None（预训练模式），则 losses.py 中会使用原始的全序列loss计算
        # 如果 loss_mask 有值（SFT模式），则只在 mask=1 的位置计算loss
        loss = train_step_fn(state, batch, loss_mask=loss_mask)
        
        # =================================================================
        # 【修改2&3结束】
        # =================================================================


        # if cfg.data.train != "text8":
        #     batch = next(train_iter)['input_ids'].to(device)
        # else:
        #     batch = next(train_iter).to(device)
        # loss = train_step_fn(state, batch)

        # flag to see if there was movement ie a full batch got computed
        if step != state['step']:
            if step % cfg.training.log_freq == 0:
                dist.all_reduce(loss)
                loss /= world_size

                mprint("step: %d, training_loss: %.5e" % (step, loss.item()))
            
            if step % cfg.training.snapshot_freq_for_preemption == 0 and rank == 0:
                utils.save_checkpoint(checkpoint_meta_dir, state)

            if step % cfg.training.eval_freq == 0:
                # =============================================================
                # 【修改4】获取评估batch - 根据模式获取不同的数据
                # =============================================================
                
                if sft_mode:
                    # SFT模式：获取 input_ids 和 loss_mask
                    eval_batch_data = next(eval_iter)
                    eval_batch = eval_batch_data['input_ids'].to(device)
                    eval_loss_mask = eval_batch_data['loss_mask'].to(device)
                else:
                    # 预训练模式
                    if cfg.data.valid != "text8":
                        eval_batch = next(eval_iter)['input_ids'].to(device)
                    else:
                        eval_batch = next(train_iter).to(device)  # 注意：原代码这里用的是train_iter
                    eval_loss_mask = None
                
                # =============================================================
                # 【修改5】调用评估步骤 - 传入 loss_mask
                # =============================================================
                
                eval_loss = eval_step_fn(state, eval_batch, loss_mask=eval_loss_mask)
                
                # =============================================================
                # 【修改4&5结束】
                # =============================================================

                # if cfg.data.valid != "text8":
                #     eval_batch = next(eval_iter)['input_ids'].to(device)
                # else:
                #     eval_batch = next(train_iter).to(device)
                # eval_loss = eval_step_fn(state, eval_batch)

                dist.all_reduce(eval_loss)
                eval_loss /= world_size

                mprint("step: %d, evaluation_loss: %.5e" % (step, eval_loss.item()))

            if step > 0 and step % cfg.training.snapshot_freq == 0 or step == num_train_steps:
                # Save the checkpoint.
                save_step = step // cfg.training.snapshot_freq
                if rank == 0:
                    utils.save_checkpoint(os.path.join(
                        checkpoint_dir, f'checkpoint_{save_step}.pth'), state)

                # Generate and save samples
                if cfg.training.snapshot_sampling:
                    mprint(f"Generating text at step: {step}")

                    this_sample_dir = os.path.join(sample_dir, "iter_{}".format(step))
                    utils.makedirs(this_sample_dir)

                    ema.store(score_model.parameters())
                    ema.copy_to(score_model.parameters())
                    sample = sampling_fn(score_model)
                    ema.restore(score_model.parameters())

                    sentences = tokenizer.batch_decode(sample)
                    
                    file_name = os.path.join(this_sample_dir, f"sample_{rank}.txt")
                    with open(file_name, 'w') as file:
                        for sentence in sentences:
                            file.write(sentence + "\n")
                            file.write("============================================================================================\n")

                    if cfg.eval.perplexity:
                        with torch.no_grad():
                            eval_model = GPT2LMHeadModel.from_pretrained("gpt2-large").to(device).eval()
                            batches = sample.shape[0] // cfg.eval.perplexity_batch_size
                            total_perplexity = 0
                            for i in range(batches):
                                s = sample[i * cfg.eval.perplexity_batch_size:(i + 1) * cfg.eval.perplexity_batch_size]
                                loss, logits = eval_model(s, labels=s)[:2]
                                logits = logits.transpose(-1, -2)
                                perplexity = F.cross_entropy(logits[..., :-1], s[..., 1:], reduction="none").mean(dim=-1).exp().mean()
                                total_perplexity += perplexity
                            total_perplexity /= batches
                            dist.all_reduce(total_perplexity)
                            total_perplexity /= world_size
                            mprint(f"Generative Perplexity at step: {step}. Perplexity: {total_perplexity:.3f}.")

                            del eval_model, logits, loss

                    dist.barrier()
