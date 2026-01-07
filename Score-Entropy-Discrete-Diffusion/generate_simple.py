# import torch
# import os
# import math
# import glob
# import gc
# from omegaconf import OmegaConf
# from transformers import GPT2TokenizerFast
# from model import SEDD
# from model.ema import ExponentialMovingAverage

# # ==========================================
# # 1. 严格保留你的加载与路径逻辑
# # ==========================================
# def load_config():
#     """保留你原来的配置加载逻辑"""
#     try:
#         # 优先尝试加载你本地的配置文件
#         if os.path.exists('configs/config_sft.yaml'):
#             cfg = OmegaConf.load('configs/config_sft.yaml')
#             # 尝试合并 model config
#             if os.path.exists('configs/model/medium.yaml'):
#                 model_cfg = OmegaConf.load('configs/model/medium.yaml')
#                 cfg.model = model_cfg
#             return cfg
#     except Exception as e:
#         print(f"⚠️ 加载本地配置失败: {e}，将使用默认配置")
    
#     # 保底配置（防止文件缺失导致脚本直接挂掉）
#     return OmegaConf.create({
#         "model": {
#             "hidden_size": 1024, "cond_dim": 1024, "n_heads": 16, "n_blocks": 24, 
#             "dropout": 0.1, "scale_by_sigma": True
#         },
#         "tokens": 50257,
#         "noise": {"type": "loglinear", "sigma_min": 1e-4, "sigma_max": 20},
#         "graph": {"type": "absorb"}
#     })

# def load_model_simple(checkpoint_path, pretrained_path, device):
#     """加载模型：保留你的逻辑，增加EMA支持"""
#     cfg = load_config()
#     # 强制覆盖 tokens 数量，防止配置不一致
#     cfg.tokens = 50257 
    
#     print(f"Building model on {device}...")
#     model = SEDD(cfg).to(device)
    
#     if checkpoint_path and os.path.exists(checkpoint_path):
#         print(f"📂 Loading SFT Checkpoint: {checkpoint_path}")
#         ckpt = torch.load(checkpoint_path, map_location=device)
        
#         # 优先尝试加载 EMA 权重（如果有），否则加载普通权重
#         if 'ema' in ckpt:
#             print("   Using EMA weights (Best Quality)")
#             ema = ExponentialMovingAverage(model.parameters(), decay=0.99)
#             ema.load_state_dict(ckpt['ema'])
#             ema.copy_to(model.parameters())
#         elif 'model' in ckpt:
#             model.load_state_dict(ckpt['model'])
#         else:
#             model.load_state_dict(ckpt)
#     else:
#         print(f"💿 Loading Pretrained: {pretrained_path}")
#         ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
#         if not os.path.exists(ckpt_file):
#             print(f"❌ Error: File not found {ckpt_file}")
#             return None, cfg
            
#         model.load_state_dict(torch.load(ckpt_file, map_location=device), strict=False)
    
#     model.eval()
#     return model, cfg

# # ==========================================
# # 2. 修正采样算法 (这是生成正常的关键)
# # ==========================================
# def get_sigma_schedule(steps, sigma_min=1e-4, sigma_max=20):
#     """生成 LogLinear 噪声调度 (SEDD专用)"""
#     t = torch.linspace(1, 0, steps)
#     log_sigma_min = math.log(sigma_min)
#     log_sigma_max = math.log(sigma_max)
#     return torch.exp((1 - t) * log_sigma_min + t * log_sigma_max)

# def generate_absorb(model, tokenizer, prompt, max_tokens=100, steps=64, device='cuda', temperature=0.8):
#     """
#     修正后的采样函数：
#     1. 使用正确的 Sigma (20 -> 1e-4)
#     2. 使用 Absorbing 逻辑 (填空而不是覆盖)
#     """
#     model.eval()
#     mask_token = 50257
    
#     prompt_ids = tokenizer.encode(prompt)
#     prompt_len = len(prompt_ids)
#     total_len = min(prompt_len + max_tokens, 1024)
    
#     # 初始化：Prompt + 全MASK
#     x = torch.full((1, total_len), mask_token, dtype=torch.long, device=device)
#     x[0, :prompt_len] = torch.tensor(prompt_ids, device=device)
    
#     # 获取正确的噪声阶梯
#     sigmas = get_sigma_schedule(steps).to(device)
    
#     with torch.no_grad():
#         for i, sigma in enumerate(sigmas):
#             sigma_input = sigma.unsqueeze(0)
            
#             with torch.cuda.amp.autocast():
#                 logits = model(x, sigma_input)
            
#             # 只看 Response 部分的 logits
#             response_logits = logits[0, prompt_len:total_len, :tokenizer.vocab_size]
#             probs = torch.softmax(response_logits / temperature, dim=-1)
#             x0_hat = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
#             # --- Absorbing 核心逻辑 ---
#             # 计算当前步应该保留多少 Mask
#             t_next = (steps - i - 1) / steps
#             num_response_tokens = total_len - prompt_len
#             n_keep_mask = int(num_response_tokens * t_next)
            
#             # 找出当前还是 mask 的位置
#             current_masks = (x[0, prompt_len:total_len] == mask_token)
#             current_mask_indices = torch.where(current_masks)[0]
#             n_current_masks = len(current_mask_indices)
            
#             # 需要揭开多少个?
#             n_reveal = max(0, n_current_masks - n_keep_mask)
            
#             if n_reveal > 0:
#                 # 随机选择要揭开的位置
#                 perm = torch.randperm(n_current_masks, device=device)
#                 indices_to_reveal = current_mask_indices[perm[:n_reveal]]
#                 # 填入预测值
#                 x[0, prompt_len + indices_to_reveal] = x0_hat[indices_to_reveal]
            
#             # 最后一步强制填满
#             if i == steps - 1:
#                  x[0, prompt_len:total_len] = torch.where(
#                      x[0, prompt_len:total_len] == mask_token,
#                      x0_hat,
#                      x[0, prompt_len:total_len]
#                  )

#     tokens = x[0].cpu().tolist()
#     tokens = [t for t in tokens if t < tokenizer.vocab_size]
#     return tokenizer.decode(tokens)

# # ==========================================
# # 3. 主函数
# # ==========================================
# def main():
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"🚀 Device: {device}")
    
#     # 本地 Tokenizer 加载逻辑
#     local_tokenizer = './pretrained/gpt2-tokenizer'
#     if os.path.exists(local_tokenizer):
#         print(f"📦 Loading tokenizer from local: {local_tokenizer}")
#         tokenizer = GPT2TokenizerFast.from_pretrained(local_tokenizer, local_files_only=True)
#     else:
#         print("🌐 Downloading tokenizer...")
#         tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

#     test_prompts = [
#         "Question: Name 3 benefits of exercise\nAnswer:",
#         "User: How are you?\nAssistant:",
#         "The capital of China is",
#     ]

#     # --- 阶段 1: 原版模型 ---
#     print("\n" + "="*50)
#     print("STAGE 1: Base Model (Original)")
#     print("="*50)
#     try:
#         model_base, _ = load_model_simple(None, 'pretrained/sedd-medium', device)
#         if model_base:
#             for prompt in test_prompts:
#                 print(f"Input: {prompt.strip()}")
#                 out = generate_absorb(model_base, tokenizer, prompt)
#                 print(f"Output: {out[len(prompt):].strip()}")
#                 print("-" * 30)
#             del model_base
#             torch.cuda.empty_cache()
#     except Exception as e:
#         print(f"Skipping Base Model: {e}")

#     # --- 阶段 2: SFT 模型 ---
#     print("\n" + "="*50)
#     print("STAGE 2: SFT Model (Fine-tuned)")
#     print("="*50)
    
#     # # 恢复你原来的 exp_local 搜索逻辑
#     # checkpoints = glob.glob('exp_local/sft/**/checkpoint*.pth', recursive=True)
#     # 修改为你的实际输出目录 /root/autodl-tmp/exp_output/sft
#     checkpoints = glob.glob('/root/autodl-tmp/exp_output/sft/**/checkpoint*.pth', recursive=True)

#     valid_ckpts = [c for c in checkpoints if 'checkpoint_' in c and 'meta' not in c]
    
#     if valid_ckpts:
#         # 按时间排序找最新的
#         latest_ckpt = max(valid_ckpts, key=os.path.getmtime)
#         print(f"📍 Found checkpoint: {latest_ckpt}")
        
#         model_sft, _ = load_model_simple(latest_ckpt, 'pretrained/sedd-medium', device)
#         for prompt in test_prompts:
#             print(f"Input: {prompt.strip()}")
#             out = generate_absorb(model_sft, tokenizer, prompt)
#             print(f"Output: {out[len(prompt):].strip()}")
#             print("-" * 30)
#     else:
#         print("❌ No SFT checkpoint found in 'exp_local/sft/...'")
#         print("   Current glob path: exp_local/sft/**/checkpoint*.pth")

# if __name__ == "__main__":
#     main()
import torch
import os
import math
import glob
from omegaconf import OmegaConf
from transformers import GPT2TokenizerFast
from model import SEDD
from model.ema import ExponentialMovingAverage

# ==========================================
# 配置与模型加载
# ==========================================
def load_config():
    """加载配置文件"""
    try:
        if os.path.exists('configs/config_sft.yaml'):
            cfg = OmegaConf.load('configs/config_sft.yaml')
            if os.path.exists('configs/model/medium.yaml'):
                model_cfg = OmegaConf.load('configs/model/medium.yaml')
                cfg.model = model_cfg
            return cfg
    except Exception as e:
        print(f"⚠️ 配置加载失败: {e}，使用默认配置")
    
    return OmegaConf.create({
        "model": {
            "hidden_size": 1024, "cond_dim": 1024, "n_heads": 16, "n_blocks": 24, 
            "dropout": 0.1, "scale_by_sigma": True
        },
        "tokens": 50257,
        "noise": {"type": "loglinear", "sigma_min": 1e-4, "sigma_max": 20},
        "graph": {"type": "absorb"}
    })

def load_model_simple(checkpoint_path, pretrained_path, device):
    """加载模型（支持EMA）"""
    cfg = load_config()
    cfg.tokens = 50257 
    
    print(f"🔧 Building model on {device}...")
    model = SEDD(cfg).to(device)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"📂 Loading SFT Checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        
        if 'ema' in ckpt:
            print("   ✅ Using EMA weights (Best Quality)")
            ema = ExponentialMovingAverage(model.parameters(), decay=0.99)
            ema.load_state_dict(ckpt['ema'])
            ema.copy_to(model.parameters())
        elif 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
        else:
            model.load_state_dict(ckpt)
    else:
        print(f"💿 Loading Pretrained: {pretrained_path}")
        ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
        if not os.path.exists(ckpt_file):
            print(f"❌ File not found: {ckpt_file}")
            return None, cfg
        model.load_state_dict(torch.load(ckpt_file, map_location=device), strict=False)
    
    model.eval()
    return model, cfg

# ==========================================
# 格式化函数（与训练时完全一致）
# ==========================================
def format_prompt(instruction, input_text=""):
    """
    🔴 关键：必须和 data.py 中的 TEMPLATE 完全一致！
    """
    if input_text.strip():
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    else:
        prompt = f"""### Instruction:
{instruction}

### Response:
"""
    return prompt

# ==========================================
# 采样算法
# ==========================================
def get_sigma_schedule(steps, sigma_min=1e-4, sigma_max=20):
    """LogLinear 噪声调度"""
    t = torch.linspace(1, 0, steps)
    log_sigma_min = math.log(sigma_min)
    log_sigma_max = math.log(sigma_max)
    return torch.exp((1 - t) * log_sigma_min + t * log_sigma_max)

def generate_absorb(model, tokenizer, prompt, max_tokens=150, steps=64, device='cuda', temperature=0.9):
    """
    Absorbing 状态采样（逐步填空）
    """
    model.eval()
    mask_token = tokenizer.vocab_size  # 50257
    
    # 编码 prompt
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    prompt_len = len(prompt_ids)
    total_len = min(prompt_len + max_tokens, 1024)
    
    # 初始化：Prompt + MASK tokens
    x = torch.full((1, total_len), mask_token, dtype=torch.long, device=device)
    x[0, :prompt_len] = torch.tensor(prompt_ids, device=device)
    
    # 噪声调度
    sigmas = get_sigma_schedule(steps).to(device)
    
    with torch.no_grad():
        for i, sigma in enumerate(sigmas):
            sigma_input = sigma.unsqueeze(0)
            
            # 模型预测
            with torch.cuda.amp.autocast():
                logits = model(x, sigma_input)
            
            # 只处理 Response 区域
            response_logits = logits[0, prompt_len:total_len, :tokenizer.vocab_size]
            probs = torch.softmax(response_logits / temperature, dim=-1)
            x0_hat = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
            # Absorbing 逻辑：逐步揭开 mask
            t_next = (steps - i - 1) / steps
            num_response_tokens = total_len - prompt_len
            n_keep_mask = int(num_response_tokens * t_next)
            
            current_masks = (x[0, prompt_len:total_len] == mask_token)
            current_mask_indices = torch.where(current_masks)[0]
            n_current_masks = len(current_mask_indices)
            
            n_reveal = max(0, n_current_masks - n_keep_mask)
            
            if n_reveal > 0:
                perm = torch.randperm(n_current_masks, device=device)
                indices_to_reveal = current_mask_indices[perm[:n_reveal]]
                x[0, prompt_len + indices_to_reveal] = x0_hat[indices_to_reveal]
            
            # 最后一步强制填满
            if i == steps - 1:
                x[0, prompt_len:total_len] = torch.where(
                    x[0, prompt_len:total_len] == mask_token,
                    x0_hat,
                    x[0, prompt_len:total_len]
                )
    
    # 解码
    tokens = x[0].cpu().tolist()
    tokens = [t for t in tokens if t < tokenizer.vocab_size]
    return tokenizer.decode(tokens, skip_special_tokens=False)

# ==========================================
# 主测试函数
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Device: {device}")
    
    # 加载 Tokenizer
    local_tokenizer = './pretrained/gpt2-tokenizer'
    if os.path.exists(local_tokenizer):
        print(f"📦 Loading tokenizer from: {local_tokenizer}")
        tokenizer = GPT2TokenizerFast.from_pretrained(local_tokenizer, local_files_only=True)
    else:
        print("🌐 Downloading tokenizer from Hugging Face...")
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    
    # 测试用例（与训练数据格式一致）
    test_cases = [
        {
            "instruction": "Name 3 benefits of exercise",
            "input": ""
        },
        {
            "instruction": "Create a new flavor of cornbread.",
            "input": ""
        },
        {
            "instruction": "Make a list of 3 things to do to preserve the environment",
            "input": ""
        },
        {
            "instruction": "Name one legal action against cyberbullying",
            "input": ""
        }
    ]

    # ===== 阶段 1: 原版模型 =====
    print("\n" + "="*60)
    print("STAGE 1: Base Model (Pretrained)")
    print("="*60)
    try:
        model_base, _ = load_model_simple(None, 'pretrained/sedd-medium', device)
        if model_base:
            for case in test_cases[:2]:  # 只测试前2个
                prompt = format_prompt(case["instruction"], case["input"])
                print(f"\n📝 Instruction: {case['instruction']}")
                if case["input"]:
                    print(f"📥 Input: {case['input']}")
                
                output = generate_absorb(model_base, tokenizer, prompt, max_tokens=100)
                response = output[len(prompt):].strip()
                print(f"💬 Base Response: {response[:200]}...")
                print("-" * 60)
            
            del model_base
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"⚠️ Skipping Base Model: {e}")

    # ===== 阶段 2: SFT 模型 =====
    print("\n" + "="*60)
    print("STAGE 2: SFT Model (Fine-tuned)")
    print("="*60)
    
    checkpoints = glob.glob('/root/autodl-tmp/exp_output/sft/**/checkpoint*.pth', recursive=True)
    valid_ckpts = [c for c in checkpoints if 'checkpoint_' in c and 'meta' not in c]
    
    if not valid_ckpts:
        print("❌ No SFT checkpoint found!")
        print("   Search path: /root/autodl-tmp/exp_output/sft/**/checkpoint*.pth")
        return
    
    latest_ckpt = max(valid_ckpts, key=os.path.getmtime)
    print(f"📍 Using checkpoint: {latest_ckpt}")
    
    model_sft, _ = load_model_simple(latest_ckpt, 'pretrained/sedd-medium', device)
    
    for case in test_cases:
        prompt = format_prompt(case["instruction"], case["input"])
        print(f"\n📝 Instruction: {case['instruction']}")
        if case["input"]:
            print(f"📥 Input: {case['input']}")
        
        output = generate_absorb(
            model_sft, 
            tokenizer, 
            prompt, 
            max_tokens=200,  # 增加生成长度
            steps=64, 
            temperature=0.8
        )
        
        # 只提取 Response 部分
        response = output[len(prompt):].strip()
        print(f"✅ SFT Response:\n{response}")
        print("=" * 60)

if __name__ == "__main__":
    main()
