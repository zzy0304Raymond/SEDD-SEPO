"""
基于项目原有采样代码测试 SFT 模型
"""
import torch
import argparse
import os
import sampling
from transformers import GPT2TokenizerFast
from omegaconf import OmegaConf

def load_sft_model(checkpoint_path, pretrained_path, device):
    """加载 SFT 模型"""
    from model import SEDD
    from model.ema import ExponentialMovingAverage
    import noise_lib
    import graph_lib
    
    # 加载配置
    cfg = OmegaConf.load('configs/config_sft.yaml')
    model_cfg = OmegaConf.load('configs/model/medium.yaml')
    cfg.model = model_cfg
    
    # 创建 graph 和 noise
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg)
    
    # 创建模型
    model = SEDD(cfg).to(device)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading SFT checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        
        # 优先使用 EMA 权重
        if 'ema' in ckpt:
            print("Using EMA weights")
            ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
            ema.load_state_dict(ckpt['ema'])
            ema.copy_to(model.parameters())
        elif 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
        else:
            model.load_state_dict(ckpt)
    else:
        print(f"Loading pretrained: {pretrained_path}")
        ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
        model.load_state_dict(torch.load(ckpt_file, map_location=device))
    
    model.eval()
    return model, graph, noise

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="SFT checkpoint path")
    parser.add_argument("--pretrained", type=str, default="pretrained/sedd-medium")
    parser.add_argument("--prompt", type=str, default="Human: What is the capital of France?\n\nAssistant:")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 加载 tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained(
        './pretrained/gpt2-tokenizer', 
        local_files_only=True
    )
    
    # 自动查找最新 checkpoint
    if args.checkpoint is None:
        import glob
        ckpts = glob.glob('exp_local/sft/**/checkpoint_*.pth', recursive=True)
        ckpts = [c for c in ckpts if 'meta' not in c]
        if ckpts:
            args.checkpoint = max(ckpts, key=lambda x: int(x.split('checkpoint_')[-1].split('.')[0]))
            print(f"Found checkpoint: {args.checkpoint}")
    
    # 加载模型
    model, graph, noise = load_sft_model(args.checkpoint, args.pretrained, device)
    
    # 准备 prompt
    prefix_ids = tokenizer.encode(args.prompt)
    prefix_len = len(prefix_ids)
    total_len = min(prefix_len + args.max_tokens, 1024)
    
    print(f"Prompt length: {prefix_len}")
    print(f"Total length: {total_len}")
    
    # 设置条件：固定 prefix 位置
    input_ids = torch.tensor(prefix_ids, device=device)[None].repeat(args.batch_size, 1)
    input_locs = list(range(prefix_len))
    
    def proj_fun(x):
        """投影函数：保持 prompt 不变"""
        x[:, input_locs] = input_ids
        return x
    
    # 采样
    print(f"\nSampling with {args.steps} steps...")
    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (args.batch_size, total_len), 'analytic', args.steps, 
        device=device, proj_fun=proj_fun
    )
    
    with torch.no_grad():
        samples = proj_fun(sampling_fn(model))
    
    # 解码
    text_samples = tokenizer.batch_decode(samples)
    
    print("\n" + "="*60)
    print("Generated Output:")
    print("="*60)
    for i, text in enumerate(text_samples):
        print(f"\n--- Sample {i+1} ---")
        print(text)
        print("\n--- Response only ---")
        if "Assistant:" in text:
            response = text.split("Assistant:")[-1].strip()
            print(response)
    print("="*60)

if __name__ == "__main__":
    main()
