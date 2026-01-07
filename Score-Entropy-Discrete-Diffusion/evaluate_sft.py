"""
评估 SFT 模型效果，并与原模型对比
"""

import torch
import json
import argparse
from transformers import GPT2TokenizerFast
from model import SEDD
from model.ema import ExponentialMovingAverage
import sampling
import graph_lib
import noise_lib
from omegaconf import OmegaConf
import os

def load_model(config_path, checkpoint_path, device):
    """加载模型"""
    # 加载配置
    cfg = OmegaConf.load(config_path)
    
    # 构建图结构
    graph = graph_lib.get_graph(cfg, device)
    
    # 构建噪声调度
    noise = noise_lib.get_noise(cfg)
    
    # 构建模型
    model = SEDD(cfg, graph, noise).to(device)
    
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif 'ema' in checkpoint:
        # 使用 EMA 权重
        ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
        ema.load_state_dict(checkpoint['ema'])
        ema.copy_to(model.parameters())
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model, graph, noise, cfg

def load_pretrained_model(pretrained_path, config_path, device):
    """加载原始预训练模型"""
    cfg = OmegaConf.load(config_path)
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg)
    model = SEDD(cfg, graph, noise).to(device)
    
    # 加载预训练权重
    ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
    pretrained_weights = torch.load(ckpt_file, map_location=device)
    model.load_state_dict(pretrained_weights)
    model.eval()
    return model, graph, noise

def generate_text(model, graph, noise, tokenizer, prompt, cfg, device, 
                  num_samples=1, steps=128):
    """生成文本"""
    model.eval()
    
    # 编码 prompt
    prompt_ids = tokenizer.encode(prompt)
    prompt_len = len(prompt_ids)
    seq_len = cfg.model.length  # 1024
    
    with torch.no_grad():
        # 初始化：prompt + [MASK] tokens
        x = torch.full((num_samples, seq_len), graph.mask_token, device=device)
        x[:, :prompt_len] = torch.tensor(prompt_ids, device=device)
        
        # 创建条件掩码（prompt 部分不变）
        cond_mask = torch.zeros(num_samples, seq_len, dtype=torch.bool, device=device)
        cond_mask[:, :prompt_len] = True
        
        # 使用采样器生成
        def denoise_fn(x, sigma):
            with torch.cuda.amp.autocast():
                return model(x, sigma)
        
        # 简化的采样过程
        samples = sampling.sample_conditional(
            denoise_fn=denoise_fn,
            graph=graph,
            noise=noise,
            x_init=x,
            cond_mask=cond_mask,
            steps=steps,
            device=device
        )
    
    # 解码生成的文本
    generated_texts = []
    for i in range(num_samples):
        tokens = samples[i].cpu().tolist()
        # 过滤掉特殊 token
        tokens = [t for t in tokens if t < tokenizer.vocab_size]
        text = tokenizer.decode(tokens)
        generated_texts.append(text)
    
    return generated_texts

def simple_generate(model, graph, noise, tokenizer, prompt, cfg, device, 
                    max_new_tokens=100, steps=64):
    """简化版生成（用于快速测试）"""
    model.eval()
    
    prompt_ids = tokenizer.encode(prompt)
    prompt_len = len(prompt_ids)
    total_len = min(prompt_len + max_new_tokens, cfg.model.length)
    
    with torch.no_grad():
        # 初始化序列
        x = torch.full((1, total_len), graph.mask_token, device=device)
        x[0, :prompt_len] = torch.tensor(prompt_ids, device=device)
        
        # 逐步去噪
        sigmas = torch.linspace(1, 0.01, steps, device=device)
        
        for sigma in sigmas:
            sigma_batch = sigma.unsqueeze(0)
            with torch.cuda.amp.autocast():
                logits = model(x, sigma_batch)
            
            # 只更新非 prompt 部分
            probs = torch.softmax(logits[0, prompt_len:total_len], dim=-1)
            new_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
            # 根据 sigma 决定是否更新
            mask = torch.rand(total_len - prompt_len, device=device) < sigma
            x[0, prompt_len:total_len] = torch.where(
                mask, 
                x[0, prompt_len:total_len], 
                new_tokens
            )
    
    # 解码
    tokens = x[0].cpu().tolist()
    tokens = [t for t in tokens if t < tokenizer.vocab_size]
    return tokenizer.decode(tokens)


def evaluate_on_prompts(model, graph, noise, tokenizer, prompts, cfg, device):
    """在多个 prompt 上评估"""
    results = []
    for prompt in prompts:
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"{'='*60}")
        
        generated = simple_generate(
            model, graph, noise, tokenizer, prompt, cfg, device,
            max_new_tokens=100, steps=64
        )
        print(f"Generated: {generated}")
        results.append({
            'prompt': prompt,
            'generated': generated
        })
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sft_checkpoint', type=str, required=True,
                        help='SFT 模型 checkpoint 路径')
    parser.add_argument('--pretrained_path', type=str, default='pretrained/sedd-medium',
                        help='原始预训练模型路径')
    parser.add_argument('--config', type=str, default='configs/config_sft.yaml',
                        help='配置文件路径')
    parser.add_argument('--prompts_file', type=str, default=None,
                        help='测试 prompt 文件（JSON 格式）')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载 tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    
    # 默认测试 prompts
    test_prompts = [
        "Question: What is the capital of France?\nAnswer:",
        "Question: How do I make coffee?\nAnswer:",
        "Question: What is machine learning?\nAnswer:",
        "Human: Hello, how are you?\nAssistant:",
        "Human: Tell me a joke.\nAssistant:",
    ]
    
    # 如果提供了 prompts 文件，从文件加载
    if args.prompts_file:
        with open(args.prompts_file, 'r') as f:
            test_prompts = json.load(f)
    
    # ===== 评估 SFT 模型 =====
    print("\n" + "="*60)
    print("Evaluating SFT Model")
    print("="*60)
    
    sft_model, graph, noise, cfg = load_model(
        args.config, args.sft_checkpoint, device
    )
    
    sft_results = evaluate_on_prompts(
        sft_model, graph, noise, tokenizer, test_prompts, cfg, device
    )
    
    # 释放显存
    del sft_model
    torch.cuda.empty_cache()
    
    # ===== 评估原始模型 =====
    print("\n" + "="*60)
    print("Evaluating Original Pretrained Model")
    print("="*60)
    
    orig_model, graph, noise = load_pretrained_model(
        args.pretrained_path, args.config, device
    )
    
    orig_results = evaluate_on_prompts(
        orig_model, graph, noise, tokenizer, test_prompts, cfg, device
    )
    
    # ===== 对比结果 =====
    print("\n" + "="*60)
    print("COMPARISON: SFT vs Original")
    print("="*60)
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"\n[Original Model]:")
        print(orig_results[i]['generated'])
        print(f"\n[SFT Model]:")
        print(sft_results[i]['generated'])
    
    # 保存结果
    comparison = {
        'prompts': test_prompts,
        'sft_results': sft_results,
        'original_results': orig_results
    }
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    
    print("\n\nResults saved to evaluation_results.json")


if __name__ == "__main__":
    main()
