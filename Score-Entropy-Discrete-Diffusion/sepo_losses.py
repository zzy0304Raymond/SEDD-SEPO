"""
SEPO: Score Entropy Policy Optimization
Based on: "Fine-Tuning Discrete Diffusion Models with Policy Gradient Methods"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class SEPOConfig:
    """SEPO 配置"""
    clip_epsilon: float = 0.2
    kl_coef: float = 0.1
    algorithm: str = "grpo"  # "ppo" or "grpo"
    group_size: int = 8


class SEPOLoss:
    """
    SEPO Loss 计算
    
    核心公式 (论文 Eq. 10):
    ℓ^A(θ) = E_{x~π(θ_old)} [ Σ_{y≠x} w_{x,y} · log s_θ(x, 0)_y ]
    
    其中:
    w_{x,y} = π_y(θ) · clip(r_{x,y}, 1-ε, 1+ε) · A(x)
    r_{x,y} = [π_y(θ)/π_y(θ_old)] · [s_{θ_old}(x,0)_y / s_θ(x,0)_y]
    """
    
    def __init__(self, config: SEPOConfig):
        self.config = config
        self.clip_eps = config.clip_epsilon
        self.kl_coef = config.kl_coef
        self.algorithm = config.algorithm
        self.group_size = config.group_size
    
    def compute_concrete_score(
        self, 
        model: nn.Module, 
        x: torch.Tensor,  # [B, L]
        sigma: torch.Tensor,  # [B]
    ) -> torch.Tensor:
        """
        计算 concrete score s_θ(x, t)_y
        
        Returns:
            log_score: [B, L, V] - log s_θ(x, t)_y for all y in vocabulary
        """
        # 调用 SEDD 的 score 函数
        # 注意：SEDD 返回的是 log score
        log_score = model(x, sigma)  # [B, L, V]
        return log_score
    
    def compute_ratio(
        self,
        log_score_actor: torch.Tensor,     # [B, L, V]
        log_score_old: torch.Tensor,       # [B, L, V]
        log_score_ref: torch.Tensor,       # [B, L, V] (optional, for KL)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算重要性采样比率 r_{x,y}
        
        r_{x,y} = [π_y(θ)/π_y(θ_old)] · [s_{θ_old}(x,0)_y / s_θ(x,0)_y]
        
        由于 s_θ(x,0)_y = π_y(θ) / π_x(θ)，我们有：
        r_{x,y} = s_{θ_old}(x,0)_y / s_θ(x,0)_y
                = exp(log_s_{θ_old} - log_s_θ)
        """
        # 计算 ratio (在 log 空间)
        log_ratio = log_score_old - log_score_actor  # [B, L, V]
        ratio = torch.exp(log_ratio)
        
        # Clipping
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
        
        return ratio, clipped_ratio
    
    def compute_advantage_grpo(
        self,
        rewards: torch.Tensor,  # [B]
    ) -> torch.Tensor:
        """
        GRPO style advantage: 标准化的组内奖励
        
        A(x_i) = (R(x_i) - mean(R)) / std(R)
        """
        # Reshape to groups: [B] -> [num_groups, group_size]
        B = rewards.shape[0]
        num_groups = B // self.group_size
        
        if B % self.group_size != 0:
            # Pad or truncate
            rewards = rewards[:num_groups * self.group_size]
        
        rewards_grouped = rewards.view(num_groups, self.group_size)
        
        # Compute mean and std per group
        mean_r = rewards_grouped.mean(dim=1, keepdim=True)
        std_r = rewards_grouped.std(dim=1, keepdim=True).clamp(min=1e-8)
        
        # Standardize
        advantages = (rewards_grouped - mean_r) / std_r
        
        return advantages.view(-1)  # [B]
    
    def compute_advantage_ppo(
        self,
        rewards: torch.Tensor,      # [B]
        values: torch.Tensor,       # [B] from value network
    ) -> torch.Tensor:
        """
        PPO style advantage: A(x) = R(x) - V(x)
        """
        return rewards - values
    
    def compute_loss(
        self,
        log_score_actor: torch.Tensor,   # [B, L, V] - 当前 actor
        log_score_old: torch.Tensor,     # [B, L, V] - θ_old (采样时的)
        log_score_ref: torch.Tensor,     # [B, L, V] - pretrained (for KL)
        advantages: torch.Tensor,        # [B] - 优势值
        response_mask: torch.Tensor,     # [B, L] - response 部分 mask
    ) -> Dict[str, torch.Tensor]:
        """
        计算 SEPO Loss
        
        ℓ^A(θ) = E[ Σ_{y≠x} w_{x,y} · log s_θ(x, 0)_y ]
        """
        B, L, V = log_score_actor.shape
        
        # 1. 计算 ratio 和 clipped ratio
        ratio, clipped_ratio = self.compute_ratio(
            log_score_actor, log_score_old, log_score_ref
        )
        
        # 2. 计算 π_y(θ) (通过 softmax 近似)
        # 从 log score 恢复概率: s_θ(x,0)_y ≈ π_y(θ)/π_x(θ)
        # 但我们需要的是 π_y(θ) 本身
        # 这里使用 softmax 近似
        pi_y = F.softmax(log_score_actor, dim=-1)  # [B, L, V]
        
        # 3. 计算权重 w_{x,y}
        # w_{x,y} = π_y(θ) · clip(r_{x,y}, 1-ε, 1+ε) · A(x)
        advantages_expanded = advantages.view(B, 1, 1)  # [B, 1, 1]
        
        # PPO-style: min of clipped and unclipped
        w_unclipped = pi_y * ratio * advantages_expanded
        w_clipped = pi_y * clipped_ratio * advantages_expanded
        
        # 取 min (对于正 advantage) 或 max (对于负 advantage)
        w = torch.where(
            advantages_expanded > 0,
            torch.min(w_unclipped, w_clipped),
            torch.max(w_unclipped, w_clipped)
        )
        
        # 4. Policy loss: Σ w_{x,y} · log s_θ(x, 0)_y
        # 注意：这里是最大化，所以加负号变成最小化
        policy_loss = -(w * log_score_actor).sum(dim=-1)  # [B, L]
        
        # 5. 应用 response mask
        response_mask = response_mask.float()
        policy_loss = (policy_loss * response_mask).sum(dim=-1)  # [B]
        policy_loss = policy_loss / response_mask.sum(dim=-1).clamp(min=1.0)
        policy_loss = policy_loss.mean()
        
        # 6. KL 正则化 (相对于 pretrained)
        # KL = Σ π_y(θ) * (log π_y(θ) - log π_y(θ_ref))
        log_pi_actor = F.log_softmax(log_score_actor, dim=-1)
        log_pi_ref = F.log_softmax(log_score_ref, dim=-1)
        kl_div = (pi_y * (log_pi_actor - log_pi_ref)).sum(dim=-1)  # [B, L]
        kl_div = (kl_div * response_mask).sum(dim=-1)
        kl_div = kl_div / response_mask.sum(dim=-1).clamp(min=1.0)
        kl_loss = kl_div.mean()
        
        # 7. 总 loss
        total_loss = policy_loss + self.kl_coef * kl_loss
        
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "kl_loss": kl_loss,
            "mean_ratio": ratio.mean(),
            "mean_advantage": advantages.mean(),
        }


def compute_sepo_loss_simple(
    model_actor: nn.Module,
    model_old: nn.Module,
    model_ref: nn.Module,
    noise_fn,
    samples: torch.Tensor,       # [B, L] - 生成的样本
    rewards: torch.Tensor,       # [B] - 每个样本的奖励
    response_mask: torch.Tensor, # [B, L] - response 部分
    config: SEPOConfig,
) -> Dict[str, torch.Tensor]:
    """
    简化版 SEPO loss 计算（用于快速测试）
    """
    device = samples.device
    B, L = samples.shape
    
    # 使用 t=0 的 sigma (论文中在 t=0 计算 score)
    # 对于 SEDD，t=0 对应数据分布
    sigma = torch.zeros(B, device=device) + 1e-4  # 接近 0
    
    with torch.no_grad():
        log_score_old = model_old(samples, sigma)
        log_score_ref = model_ref(samples, sigma)
    
    log_score_actor = model_actor(samples, sigma)
    
    # 计算 advantage
    if config.algorithm == "grpo":
        sepo = SEPOLoss(config)
        advantages = sepo.compute_advantage_grpo(rewards)
    else:
        raise NotImplementedError("PPO requires value network")
    
    # 计算 loss
    sepo = SEPOLoss(config)
    loss_dict = sepo.compute_loss(
        log_score_actor=log_score_actor,
        log_score_old=log_score_old,
        log_score_ref=log_score_ref,
        advantages=advantages,
        response_mask=response_mask,
    )
    
    return loss_dict
