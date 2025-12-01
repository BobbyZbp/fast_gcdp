import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    timesteps: int = 64
    beta_start: float = 1e-4
    beta_end: float = 0.02
    schedule: str = "cosine"  # or "linear"


def make_beta_schedule(config: DiffusionConfig) -> torch.Tensor:
    T = config.timesteps
    if config.schedule == "linear":
        betas = torch.linspace(config.beta_start, config.beta_end, T)
    elif config.schedule == "cosine":
        steps = T + 1
        s = 0.008
        x = torch.linspace(0, T, steps)
        alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, min=1e-5, max=0.999)
    else:
        raise ValueError(f"Unknown schedule {config.schedule}")
    return betas


class Diffusion:
    """
    DDPM-style diffusion on action space.
    """

    def __init__(self, config: DiffusionConfig, device: torch.device):
        self.config = config
        self.device = device
        betas = make_beta_schedule(config).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=device), alphas_cumprod[:-1]], dim=0
        )

        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """
        Forward process: q(x_t | x_0).
        x0: (B, act_dim)
        t:  (B,)
        noise: (B, act_dim)
        """
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(
        self,
        model: nn.Module,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Random t, predict noise.
        """
        B = actions.size(0)
        device = actions.device
        t = torch.randint(0, self.config.timesteps, (B,), device=device)
        noise = torch.randn_like(actions)
        x_t = self.q_sample(actions, t, noise)
        pred_noise = model(obs, x_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def p_sample(self, model: nn.Module, obs: torch.Tensor, t: int, x_t: torch.Tensor) -> torch.Tensor:
        """
        One reverse step p(x_{t-1} | x_t).
        """
        batch_size = x_t.size(0)
        device = x_t.device
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

        beta_t = self.betas[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]
        posterior_var_t = self.posterior_variance[t]

        pred_noise = model(obs, x_t, t_tensor)
        mean = sqrt_recip_alpha_t * (x_t - beta_t / sqrt_one_minus_alphas_cumprod_t * pred_noise)

        if t == 0:
            return mean
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(posterior_var_t) * noise

    @torch.no_grad()
    def sample(self, model: nn.Module, obs: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        """
        Sample an action given observation.
        """
        if num_steps is None:
            num_steps = self.config.timesteps
        model.eval()
        B, _ = obs.shape
        device = obs.device
        act_dim = model.head[-1].out_features
        x_t = torch.randn(B, act_dim, device=device)
        for t in reversed(range(num_steps)):
            x_t = self.p_sample(model, obs, t, x_t)
        return x_t
