"""
SEPO 训练入口
"""

import hydra
import os
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
import json
from omegaconf import OmegaConf, open_dict

import utils
from sepo_trainer import SEPOTrainer


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def load_prompts(path: str):
    """加载 prompts 数据"""
    with open(path, 'r') as f:
        data = json.load(f)
    
    # 支持多种格式
    if isinstance(data, list):
        if isinstance(data[0], str):
            return data
        elif isinstance(data[0], dict):
            # {"prompt": "...", ...} 格式
            return [d.get('prompt', d.get('instruction', '')) for d in data]
    
    raise ValueError(f"Unknown data format in {path}")


def run_sepo(rank, world_size, cfg, port):
    """单个进程的训练函数"""
    try:
        if world_size > 1:
            setup(rank, world_size, port)
        
        torch.cuda.set_device(rank)
        
        # 加载 prompts
        prompts = load_prompts(cfg.data.prompts)
        if rank == 0:
            print(f"Loaded {len(prompts)} prompts")
        
        # 创建 trainer
        trainer = SEPOTrainer(cfg, rank=rank, world_size=world_size)
        
        # 开始训练
        trainer.train(
            prompts_dataset=prompts,
            num_outer_iterations=cfg.training.n_iters,
            num_inner_iterations=cfg.training.num_policy_updates,
            save_dir=os.path.join(cfg.work_dir, "checkpoints"),
        )
        
    finally:
        if world_size > 1:
            cleanup()


@hydra.main(version_base=None, config_path="configs", config_name="sepo_config")
def main(cfg):
    ngpus = cfg.ngpus
    
    # 设置工作目录
    work_dir = hydra.core.hydra_config.HydraConfig.get().run.dir
    utils.makedirs(work_dir)
    
    with open_dict(cfg):
        cfg.work_dir = work_dir
    
    print(f"Working directory: {work_dir}")
    print(OmegaConf.to_yaml(cfg))
    
    # 启动训练
    if ngpus > 1:
        port = int(torch.randint(10000, 20000, (1,)).item())
        mp.spawn(run_sepo, args=(ngpus, cfg, port), nprocs=ngpus, join=True)
    else:
        run_sepo(0, 1, cfg, None)


if __name__ == "__main__":
    main()
