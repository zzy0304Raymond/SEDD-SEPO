# """
# SEPO Trainer for SEDD
# """

# import os
# import torch
# import torch.nn as nn
# import torch.distributed as dist
# from torch.nn.parallel import DistributedDataParallel as DDP
# from typing import Optional, Dict, List
# from dataclasses import dataclass
# import json
# from tqdm import tqdm

# from transformers import GPT2TokenizerFast, GPT2LMHeadModel, GPT2Config
# from model import SEDD
# from model.ema import ExponentialMovingAverage
# import noise_lib
# import graph_lib
# # import sampling
# from sepo_losses import SEPOConfig, SEPOLoss


# @dataclass  
# class SEPOTrainerConfig:
#     """SEPO Trainer 配置"""
#     # 模型路径
#     pretrained_path: str
#     reward_model_path: str
    
#     # 训练参数
#     batch_size: int = 4
#     group_size: int = 8
#     num_policy_updates: int = 4
#     learning_rate: float = 1e-5
    
#     # SEPO 参数
#     clip_epsilon: float = 0.2
#     kl_coef: float = 0.1
#     algorithm: str = "grpo"
    
#     # 采样参数
#     sampling_steps: int = 128
#     max_new_tokens: int = 128
    
#     # 其他
#     device: str = "cuda"
    
# import torch.nn.functional as F

# class RewardModel(nn.Module):
#     """
#     使用 GPT-2 的负困惑度作为 reward
#     """
#     def __init__(self, model_path: str = "gpt2"):
#         super().__init__()
#         from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        
#         print(f"Loading GPT-2 for perplexity-based reward...")
#         # 使用已缓存的 gpt2
#         self.model = GPT2LMHeadModel.from_pretrained("gpt2")
#         self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
#         self.model.eval()
#         self._device = None
    
#     def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
#         device = input_ids.device
        
#         # 懒加载到 GPU
#         if self._device != device:
#             self.model.to(device)
#             self._device = device
        
#         with torch.no_grad():
#             # 截断到 GPT-2 最大长度
#             max_len = 1024
#             if input_ids.size(1) > max_len:
#                 input_ids = input_ids[:, :max_len]
            
#             outputs = self.model(input_ids, labels=input_ids)
#             logits = outputs.logits[:, :-1, :]
#             labels = input_ids[:, 1:]
            
#             loss_per_token = F.cross_entropy(
#                 logits.reshape(-1, logits.size(-1)),
#                 labels.reshape(-1),
#                 reduction='none'
#             ).view(input_ids.size(0), -1)
            
#             loss_per_sample = loss_per_token.mean(dim=-1)
#             rewards = -loss_per_sample
        
#         return rewards




# class SEPOTrainer:
#     """
#     SEPO Trainer
#     实现论文 Algorithm 1
#     """
    
#     def __init__(
#         self,
#         cfg,
#         rank: int = 0,
#         world_size: int = 1,
#     ):
#         self.cfg = cfg
#         self.rank = rank
#         self.world_size = world_size
#         self.device = torch.device(f"cuda:{rank}")
        
#         # 初始化 tokenizer
#         self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
#         if self.tokenizer.pad_token is None:
#             self.tokenizer.pad_token = self.tokenizer.eos_token
        
#         # 构建 graph 和 noise
#         self.graph = graph_lib.get_graph(cfg, self.device)
#         self.noise = noise_lib.get_noise(cfg).to(self.device)
        
#         # 初始化模型
#         self._init_models()
        
#         # SEPO config
#         self.sepo_config = SEPOConfig(
#             clip_epsilon=cfg.training.clip_epsilon,
#             kl_coef=cfg.training.kl_coef,
#             algorithm=cfg.training.algorithm,
#             group_size=cfg.training.group_size,
#         )
#         self.sepo_loss = SEPOLoss(self.sepo_config)
        
#         # Optimizer
#         self.optimizer = torch.optim.AdamW(
#             self.actor.parameters(),
#             lr=cfg.optim.lr,
#             weight_decay=cfg.optim.weight_decay,
#         )
        
#     def _init_models(self):
#         """初始化所有模型"""
#         cfg = self.cfg
        
#         # 1. Actor (可训练)
#         self.actor = SEDD(cfg).to(self.device)
        
#         # 2. Reference (冻结的预训练模型)
#         self.reference = SEDD(cfg).to(self.device)
        
#         # 3. Old policy (用于采样，每个 outer iteration 更新)
#         self.old_policy = SEDD(cfg).to(self.device)
        
#         # 加载预训练权重
#         pretrained_path = cfg.pretrained_path
#         ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
#         if os.path.exists(ckpt_file):
#             weights = torch.load(ckpt_file, map_location=self.device)
#             self.actor.load_state_dict(weights, strict=False)
#             self.reference.load_state_dict(weights, strict=False)
#             self.old_policy.load_state_dict(weights, strict=False)
#             print(f"[Rank {self.rank}] Loaded pretrained weights from {ckpt_file}")
        
#         # 冻结 reference
#         for param in self.reference.parameters():
#             param.requires_grad = False
#         self.reference.eval()
        
#         # 冻结 old_policy
#         for param in self.old_policy.parameters():
#             param.requires_grad = False
#         self.old_policy.eval()
        
#         # 4. Reward Model - 直接用 gpt2
#         self.reward_model = RewardModel("gpt2").to(self.device)
#         for param in self.reward_model.parameters():
#             param.requires_grad = False
#         self.reward_model.eval()        
        
#         # DDP 包装 actor
#         if self.world_size > 1:
#             self.actor = DDP(self.actor, device_ids=[self.rank])
        
#         # EMA
#         actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
#         self.ema = ExponentialMovingAverage(
#             actor_module.parameters(), 
#             decay=cfg.training.ema
#         )
    
#     def update_old_policy(self):
#         """更新 old policy (论文 Algorithm 1, Line 7)"""
#         actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
#         self.old_policy.load_state_dict(actor_module.state_dict())
    
#     def sample_from_policy(
#         self, 
#         prompts: List[str],
#         model: nn.Module,
#     ) -> Dict[str, torch.Tensor]:
#         """
#         从给定策略采样
#         """
#         model.eval()
#         cfg = self.cfg
        
#         max_new_tokens = getattr(cfg.sampling, 'max_new_tokens', 128)
        
#         # Tokenize prompts
#         prompt_encodings = self.tokenizer(
#             prompts,
#             padding=True,
#             truncation=True,
#             max_length=cfg.model.length - max_new_tokens,
#             return_tensors="pt",
#         )
#         prompt_ids = prompt_encodings['input_ids'].to(self.device)
#         prompt_lengths = (prompt_ids != self.tokenizer.pad_token_id).sum(dim=1)
        
#         B, prompt_len = prompt_ids.shape
#         total_len = cfg.model.length
        
#         # 初始化：prompt + MASK tokens
#         MASK_TOKEN = cfg.tokens  # absorbing state
        
#         x = torch.full((B, total_len), MASK_TOKEN, device=self.device, dtype=torch.long)
#         x[:, :prompt_len] = prompt_ids
        
#         # 使用自定义条件采样（不调用 sampling.get_sampling_fn）
#         with torch.no_grad():
#             samples = self._conditional_sample(
#                 model, x, prompt_lengths, cfg.sampling.steps
#             )
        
#         # 创建 response mask
#         response_mask = torch.zeros(B, total_len, device=self.device)
#         for i in range(B):
#             response_mask[i, prompt_lengths[i]:] = 1
        
#         return {
#             'input_ids': samples,
#             'response_mask': response_mask,
#             'prompt_lengths': prompt_lengths,
#         }


#     def _conditional_sample(
#         self,
#         model: nn.Module,
#         x_init: torch.Tensor,
#         prompt_lengths: torch.Tensor,
#         num_steps: int,
#     ) -> torch.Tensor:
#         """
#         条件采样：保持 prompt 不变，只生成 response
#         使用简化版的 Euler 采样
#         """
#         B, L = x_init.shape
#         device = x_init.device
        
#         x = x_init.clone()
#         MASK_TOKEN = self.cfg.tokens
        
#         # 时间步：从 1 到接近 0
#         timesteps = torch.linspace(1, 1e-4, num_steps + 1, device=device)
        
#         for i in range(num_steps):
#             t = timesteps[i]
#             dt = timesteps[i] - timesteps[i + 1]
            
#             # sigma for current timestep
#             sigma = self.noise(t.view(1))[0].expand(B)  # [B]
            
#             with torch.no_grad():
#                 # 获取 log score
#                 log_score = model(x, sigma)  # [B, L, V]
            
#             # 转换为概率
#             probs = torch.softmax(log_score, dim=-1)  # [B, L, V]
            
#             # 找出当前是 MASK 的位置
#             is_mask = (x == MASK_TOKEN)
            
#             # 计算跳转概率（简化版 tau-leaping）
#             # 每步有一定概率从 MASK 变成真实 token
#             jump_rate = 5.0  # 可调
#             jump_prob = dt * jump_rate
#             jump_prob = jump_prob.clamp(max=0.5)  # 防止概率过大
            
#             # 决定哪些位置要更新
#             random_vals = torch.rand_like(x.float())
#             do_jump = (random_vals < jump_prob) & is_mask
            
#             # 对要更新的位置采样新 token
#             if do_jump.any():
#                 # 获取需要采样的位置的概率
#                 flat_probs = probs[do_jump]  # [num_jumps, V]
                
#                 # 确保概率有效
#                 flat_probs = flat_probs.clamp(min=1e-10)
#                 flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True)
                
#                 # 采样
#                 new_tokens = torch.multinomial(flat_probs, 1).squeeze(-1)
#                 x[do_jump] = new_tokens
            
#             # 保护 prompt 部分不被修改
#             for b in range(B):
#                 x[b, :prompt_lengths[b]] = x_init[b, :prompt_lengths[b]]
        
#         # 最终处理：将剩余的 MASK 替换为 EOS
#         remaining_mask = (x == MASK_TOKEN)
#         if remaining_mask.any():
#             x[remaining_mask] = self.tokenizer.eos_token_id
        
#         return x

    
#     def compute_rewards(
#         self,
#         input_ids: torch.Tensor,  # [B, L]
#     ) -> torch.Tensor:
#         """
#         计算每个样本的奖励 (论文 Algorithm 1, Line 5)
#         """
#         with torch.no_grad():
#             rewards = self.reward_model(input_ids)  # [B]
#         return rewards
    
#     def train_step(
#         self,
#         samples: torch.Tensor,       # [B, L]
#         rewards: torch.Tensor,       # [B]
#         response_mask: torch.Tensor, # [B, L]
#     ) -> Dict[str, float]:
#         """
#         单次训练步骤 (论文 Algorithm 1, Line 6)
#         """
#         self.actor.train()
        
#         B, L = samples.shape
        
#         # 使用 t ≈ 0 的 sigma
#         sigma = torch.zeros(B, device=self.device) + 1e-4
        
#         # 计算各模型的 log score
#         with torch.no_grad():
#             log_score_old = self.old_policy(samples, sigma)
#             log_score_ref = self.reference(samples, sigma)
        
#         log_score_actor = self.actor(samples, sigma)
        
#         # 计算 advantage
#         if self.sepo_config.algorithm == "grpo":
#             advantages = self.sepo_loss.compute_advantage_grpo(rewards)
#         else:
#             # PPO 需要 value network，这里暂不实现
#             advantages = rewards - rewards.mean()
        
#         # 计算 SEPO loss
#         loss_dict = self.sepo_loss.compute_loss(
#             log_score_actor=log_score_actor,
#             log_score_old=log_score_old,
#             log_score_ref=log_score_ref,
#             advantages=advantages,
#             response_mask=response_mask,
#         )
        
#         # 反向传播
#         self.optimizer.zero_grad()
#         loss_dict['total_loss'].backward()
        
#         # 梯度裁剪
#         torch.nn.utils.clip_grad_norm_(
#             self.actor.parameters(), 
#             self.cfg.optim.grad_clip
#         )
        
#         self.optimizer.step()
        
#         # 更新 EMA
#         actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
#         self.ema.update(actor_module.parameters())
        
#         return {k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}
    
#     def train(
#         self,
#         prompts_dataset: List[str],
#         num_outer_iterations: int,
#         num_inner_iterations: int,  # K in paper
#         save_dir: str,
#     ):
#         """
#         完整训练循环 (论文 Algorithm 1)
        
#         Args:
#             prompts_dataset: prompt 列表
#             num_outer_iterations: S in paper
#             num_inner_iterations: K in paper (每次采样后的更新次数)
#             save_dir: 保存路径
#         """
        
#         for outer_iter in range(num_outer_iterations):
#             if self.rank == 0:
#                 print(f"\n{'='*60}")
#                 print(f"Outer Iteration {outer_iter + 1}/{num_outer_iterations}")
#                 print(f"{'='*60}")
            
#             # 1. 更新 old policy (Line 7)
#             self.update_old_policy()
            
#             # 2. 采样 prompts
#             batch_prompts = self._sample_prompts(
#                 prompts_dataset, 
#                 self.cfg.training.batch_size * self.cfg.training.group_size
#             )
            
#             # 3. 从 old policy 生成样本 (Line 4)
#             if self.rank == 0:
#                 print("Generating samples from old policy...")
            
#             sample_dict = self.sample_from_policy(batch_prompts, self.old_policy)
#             samples = sample_dict['input_ids']
#             response_mask = sample_dict['response_mask']
            
#             # 4. 计算 rewards (Line 5)
#             rewards = self.compute_rewards(samples)
            
#             if self.rank == 0:
#                 print(f"Rewards - Mean: {rewards.mean():.4f}, Std: {rewards.std():.4f}")
            
#             # 5. 多次内部更新 (Line 6, K epochs)
#             for inner_iter in range(num_inner_iterations):
#                 loss_dict = self.train_step(samples, rewards, response_mask)
                
#                 if self.rank == 0 and (inner_iter + 1) % 1 == 0:
#                     print(f"  Inner {inner_iter+1}/{num_inner_iterations}: "
#                           f"loss={loss_dict['total_loss']:.4f}, "
#                           f"policy={loss_dict['policy_loss']:.4f}, "
#                           f"kl={loss_dict['kl_loss']:.4f}")
            
#             # 6. 保存 checkpoint
#             if (outer_iter + 1) % self.cfg.training.snapshot_freq == 0:
#                 self._save_checkpoint(save_dir, outer_iter + 1)
            
#             # 7. 生成样本用于可视化
#             if self.rank == 0 and (outer_iter + 1) % 10 == 0:
#                 self._log_samples(batch_prompts[:2], outer_iter + 1)
        
#         # 最终保存
#         self._save_checkpoint(save_dir, num_outer_iterations)
    
#     def _sample_prompts(self, dataset: List[str], batch_size: int) -> List[str]:
#         """随机采样 prompts"""
#         import random
#         indices = random.sample(range(len(dataset)), min(batch_size, len(dataset)))
#         return [dataset[i] for i in indices]
    
#     def _save_checkpoint(self, save_dir: str, step: int):
#         """保存模型"""
#         if self.rank != 0:
#             return
        
#         os.makedirs(save_dir, exist_ok=True)
        
#         actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
        
#         checkpoint = {
#             'step': step,
#             'model': actor_module.state_dict(),
#             'optimizer': self.optimizer.state_dict(),
#             'ema': self.ema.state_dict(),
#         }
        
#         path = os.path.join(save_dir, f'sepo_checkpoint_{step}.pt')
#         torch.save(checkpoint, path)
#         print(f"Saved checkpoint to {path}")
    
#     def _log_samples(self, prompts: List[str], step: int):
#         """生成并打印样本"""
#         print(f"\n--- Sample generations at step {step} ---")
        
#         # 使用 EMA 权重
#         actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
#         self.ema.store(actor_module.parameters())
#         self.ema.copy_to(actor_module.parameters())
        
#         sample_dict = self.sample_from_policy(prompts, actor_module)
#         samples = sample_dict['input_ids']
        
#         for i, (prompt, sample) in enumerate(zip(prompts, samples)):
#             text = self.tokenizer.decode(sample, skip_special_tokens=True)
#             print(f"\nPrompt {i+1}: {prompt[:50]}...")
#             print(f"Generated: {text[:200]}...")
        
#         self.ema.restore(actor_module.parameters())
#         print("-" * 50)


"""
SEPO Trainer - 显存优化版
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional, Dict, List
from dataclasses import dataclass
import json
import random

from transformers import GPT2TokenizerFast, GPT2LMHeadModel
from model import SEDD
from model.ema import ExponentialMovingAverage
import noise_lib
import graph_lib
from sepo_losses import SEPOConfig, SEPOLoss


class RewardModel(nn.Module):
    """使用 GPT-2 的负困惑度作为 reward"""
    def __init__(self, model_path: str = "gpt2"):
        super().__init__()
        
        print(f"Loading GPT-2 for perplexity-based reward...")
        self.model = GPT2LMHeadModel.from_pretrained("gpt2")
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        self.model.eval()
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = input_ids.device
        self.model.to(device)
        
        with torch.no_grad():
            max_len = 1024
            if input_ids.size(1) > max_len:
                input_ids = input_ids[:, :max_len]
            
            outputs = self.model(input_ids, labels=input_ids)
            logits = outputs.logits[:, :-1, :]
            labels = input_ids[:, 1:]
            
            loss_per_token = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction='none'
            ).view(input_ids.size(0), -1)
            
            loss_per_sample = loss_per_token.mean(dim=-1)
            rewards = -loss_per_sample
        
        # 用完移回 CPU 节省显存
        self.model.to('cpu')
        torch.cuda.empty_cache()
        
        return rewards


class SEPOTrainer:
    """SEPO Trainer - 显存优化版"""
    
    def __init__(self, cfg, rank: int = 0, world_size: int = 1):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{rank}")
        
        # 初始化 tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 构建 graph 和 noise
        self.graph = graph_lib.get_graph(cfg, self.device)
        self.noise = noise_lib.get_noise(cfg).to(self.device)
        
        # 初始化模型
        self._init_models()
        
        # SEPO config
        self.sepo_config = SEPOConfig(
            clip_epsilon=cfg.training.clip_epsilon,
            kl_coef=cfg.training.kl_coef,
            algorithm=cfg.training.algorithm,
            group_size=cfg.training.group_size,
        )
        self.sepo_loss = SEPOLoss(self.sepo_config)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=cfg.optim.lr,
            weight_decay=cfg.optim.weight_decay,
        )
        
    def _init_models(self):
        """初始化所有模型 - 显存优化版"""
        cfg = self.cfg
        
        print(f"[Rank {self.rank}] Initializing models...")
        
        # 1. Actor (可训练) - 在 GPU
        self.actor = SEDD(cfg).to(self.device)
        
        # 2. Reference (冻结) - 在 CPU，需要时移到 GPU
        self.reference = SEDD(cfg)  # 先在 CPU
        
        # 3. Old policy - 在 CPU，需要时移到 GPU
        self.old_policy = SEDD(cfg)  # 先在 CPU
        
        # 加载预训练权重
        pretrained_path = cfg.pretrained_path
        ckpt_file = os.path.join(pretrained_path, 'pytorch_model.bin')
        if os.path.exists(ckpt_file):
            weights = torch.load(ckpt_file, map_location='cpu')
            self.actor.load_state_dict(weights, strict=False)
            self.reference.load_state_dict(weights, strict=False)
            self.old_policy.load_state_dict(weights, strict=False)
            print(f"[Rank {self.rank}] Loaded pretrained weights from {ckpt_file}")
        
        # 冻结 reference 和 old_policy
        for param in self.reference.parameters():
            param.requires_grad = False
        self.reference.eval()
        
        for param in self.old_policy.parameters():
            param.requires_grad = False
        self.old_policy.eval()
        
        # 4. Reward Model - 在 CPU
        self.reward_model = RewardModel("gpt2")
        for param in self.reward_model.parameters():
            param.requires_grad = False
        self.reward_model.eval()
        
        # DDP 包装
        if self.world_size > 1:
            self.actor = DDP(self.actor, device_ids=[self.rank])
        
        # EMA
        actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
        self.ema = ExponentialMovingAverage(
            actor_module.parameters(), 
            decay=cfg.training.ema
        )
        
        print(f"[Rank {self.rank}] Models initialized. Actor on GPU, others on CPU.")
        torch.cuda.empty_cache()
    
    def update_old_policy(self):
        """更新 old policy"""
        actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
        # 复制权重到 CPU
        self.old_policy.load_state_dict({
            k: v.cpu() for k, v in actor_module.state_dict().items()
        })
    
    def sample_from_policy(
        self, 
        prompts: List[str],
        use_old_policy: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """从给定策略采样"""
        cfg = self.cfg
        
        max_new_tokens = getattr(cfg.sampling, 'max_new_tokens', 64)
        
        # Tokenize prompts
        prompt_encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=cfg.model.length - max_new_tokens,
            return_tensors="pt",
        )
        prompt_ids = prompt_encodings['input_ids'].to(self.device)
        prompt_lengths = (prompt_ids != self.tokenizer.pad_token_id).sum(dim=1)
        
        B, prompt_len = prompt_ids.shape
        total_len = cfg.model.length
        
        # 初始化
        MASK_TOKEN = cfg.tokens
        x = torch.full((B, total_len), MASK_TOKEN, device=self.device, dtype=torch.long)
        x[:, :prompt_len] = prompt_ids
        
        # 临时把 old_policy 移到 GPU
        if use_old_policy:
            self.old_policy.to(self.device)
            model = self.old_policy
        else:
            model = self.actor
        
        model.eval()
        
        with torch.no_grad():
            samples = self._conditional_sample(model, x, prompt_lengths, cfg.sampling.steps)
        
        # 用完移回 CPU
        if use_old_policy:
            self.old_policy.to('cpu')
            torch.cuda.empty_cache()
        
        # 创建 response mask
        response_mask = torch.zeros(B, total_len, device=self.device)
        for i in range(B):
            response_mask[i, prompt_lengths[i]:] = 1
        
        return {
            'input_ids': samples,
            'response_mask': response_mask,
            'prompt_lengths': prompt_lengths,
        }
    
    def _conditional_sample(
        self,
        model: nn.Module,
        x_init: torch.Tensor,
        prompt_lengths: torch.Tensor,
        num_steps: int,
    ) -> torch.Tensor:
        """条件采样"""
        B, L = x_init.shape
        device = x_init.device
        
        x = x_init.clone()
        MASK_TOKEN = self.cfg.tokens
        
        timesteps = torch.linspace(1, 1e-4, num_steps + 1, device=device)
        
        for i in range(num_steps):
            t = timesteps[i]
            dt = timesteps[i] - timesteps[i + 1]
            
            sigma, _ = self.noise(t.view(1))
            sigma = sigma.expand(B)
            
            with torch.no_grad():
                log_score = model(x, sigma)
            
            probs = torch.softmax(log_score, dim=-1)
            is_mask = (x == MASK_TOKEN)
            
            jump_rate = 5.0
            jump_prob = float(dt * jump_rate)
            jump_prob = min(jump_prob, 0.5)
            
            random_vals = torch.rand_like(x.float())
            do_jump = (random_vals < jump_prob) & is_mask
            
            if do_jump.any():
                flat_probs = probs[do_jump]
                flat_probs = flat_probs.clamp(min=1e-10)
                flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True)
                new_tokens = torch.multinomial(flat_probs, 1).squeeze(-1)
                x[do_jump] = new_tokens
            
            for b in range(B):
                x[b, :prompt_lengths[b]] = x_init[b, :prompt_lengths[b]]
        
        remaining_mask = (x == MASK_TOKEN)
        if remaining_mask.any():
            x[remaining_mask] = self.tokenizer.eos_token_id
        
        return x
    
    def compute_rewards(self, input_ids: torch.Tensor) -> torch.Tensor:
        """计算 rewards"""
        with torch.no_grad():
            rewards = self.reward_model(input_ids)
        return rewards
    
    def train_step(
        self,
        samples: torch.Tensor,
        rewards: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> Dict[str, float]:
        """单次训练步骤 - 分批计算避免OOM"""
        self.actor.train()
        
        B, L = samples.shape
        sigma = torch.zeros(B, device=self.device) + 1e-4
        
        # 临时把 reference 和 old_policy 移到 GPU
        self.reference.to(self.device)
        self.old_policy.to(self.device)
        
        with torch.no_grad():
            log_score_old = self.old_policy(samples, sigma)
            log_score_ref = self.reference(samples, sigma)
        
        # 立即移回 CPU 释放显存
        self.reference.to('cpu')
        self.old_policy.to('cpu')
        torch.cuda.empty_cache()
        
        # 计算 actor 的 score
        log_score_actor = self.actor(samples, sigma)
        
        # 计算 advantage
        if self.sepo_config.algorithm == "grpo":
            advantages = self.sepo_loss.compute_advantage_grpo(rewards)
        else:
            advantages = rewards - rewards.mean()
        
        # 计算 loss
        loss_dict = self.sepo_loss.compute_loss(
            log_score_actor=log_score_actor,
            log_score_old=log_score_old,
            log_score_ref=log_score_ref,
            advantages=advantages,
            response_mask=response_mask,
        )
        
        self.optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.optim.grad_clip)
        self.optimizer.step()
        
        actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
        self.ema.update(actor_module.parameters())
        
        # 清理
        del log_score_old, log_score_ref, log_score_actor
        torch.cuda.empty_cache()
        
        return {k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}
    
    def train(
        self,
        prompts_dataset: List[str],
        num_outer_iterations: int,
        num_inner_iterations: int,
        save_dir: str,
    ):
        """完整训练循环"""
        
        for outer_iter in range(num_outer_iterations):
            if self.rank == 0:
                print(f"\n{'='*60}")
                print(f"Outer Iteration {outer_iter + 1}/{num_outer_iterations}")
                print(f"{'='*60}")
            
            self.update_old_policy()
            
            batch_size = self.cfg.training.batch_size * self.cfg.training.group_size
            batch_size = min(batch_size, len(prompts_dataset))
            indices = random.sample(range(len(prompts_dataset)), batch_size)
            batch_prompts = [prompts_dataset[i] for i in indices]
            
            if self.rank == 0:
                print(f"Generating {batch_size} samples...")
            
            sample_dict = self.sample_from_policy(batch_prompts, use_old_policy=True)
            samples = sample_dict['input_ids']
            response_mask = sample_dict['response_mask']
            
            rewards = self.compute_rewards(samples)
            
            if self.rank == 0:
                print(f"Rewards - Mean: {rewards.mean():.4f}, Std: {rewards.std():.4f}")
            
            for inner_iter in range(num_inner_iterations):
                loss_dict = self.train_step(samples, rewards, response_mask)
                
                if self.rank == 0:
                    print(f"  Inner {inner_iter+1}/{num_inner_iterations}: "
                          f"loss={loss_dict['total_loss']:.4f}, "
                          f"policy={loss_dict['policy_loss']:.4f}, "
                          f"kl={loss_dict['kl_loss']:.4f}")
            
            if (outer_iter + 1) % 20 == 0 and self.rank == 0:
                self._save_checkpoint(save_dir, outer_iter + 1)
            
            # 每轮清理显存
            torch.cuda.empty_cache()
        
        if self.rank == 0:
            self._save_checkpoint(save_dir, num_outer_iterations)
    
    def _save_checkpoint(self, save_dir: str, step: int):
        """保存模型"""
        os.makedirs(save_dir, exist_ok=True)
        actor_module = self.actor.module if hasattr(self.actor, 'module') else self.actor
        
        checkpoint = {
            'step': step,
            'model': actor_module.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'ema': self.ema.state_dict(),
        }
        
        path = os.path.join(save_dir, f'sepo_checkpoint_{step}.pt')
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
