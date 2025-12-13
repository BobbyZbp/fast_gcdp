from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import SinusoidalTimeEmbedding, Meta


class SmallCNN(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        h = self.conv(x).squeeze(-1).squeeze(-1)
        return self.fc(h)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ObsGoalEncoder(nn.Module):
    """
    h_obs = [img_obs_emb; state_obs_emb]
    h_goal = [img_goal_emb; state_goal_emb]
    cond = [h_obs; h_goal; time_emb]  # 最稳
    """
    def __init__(
        self,
        meta: Meta,
        img_emb: int = 128,
        state_emb: int = 128,
        time_emb: int = 128,
        cond_dim: int = 512,
    ):
        super().__init__()
        self.meta = meta
        self.img_enc = SmallCNN(out_dim=img_emb)
        self.obs_state_enc = MLP(meta.obs_state_dim, state_emb)
        self.goal_state_enc = MLP(meta.goal_state_dim, state_emb)

        self.time_enc = SinusoidalTimeEmbedding(dim=time_emb)

        fused_in = (img_emb + state_emb) + (img_emb + state_emb) + time_emb
        self.fuse = nn.Sequential(
            nn.Linear(fused_in, cond_dim), nn.ReLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, obs_image, obs_state, goal_image, goal_state, t):
        ho_img = self.img_enc(obs_image)
        ho_st = self.obs_state_enc(obs_state)
        h_obs = torch.cat([ho_img, ho_st], dim=-1)

        hg_img = self.img_enc(goal_image)
        hg_st = self.goal_state_enc(goal_state)
        h_goal = torch.cat([hg_img, hg_st], dim=-1)

        ht = self.time_enc(t)
        cond = torch.cat([h_obs, h_goal, ht], dim=-1)
        return self.fuse(cond)


class VelocityNet(nn.Module):
    """
    v_theta(x_t, cond) -> (B, action_dim_flat)
    """
    def __init__(self, action_dim_flat: int, cond_dim: int = 512, hidden: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim_flat + cond_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim_flat),
        )

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, cond], dim=-1))


class RectifiedFlowPolicy(nn.Module):
    def __init__(self, meta: Meta, img_emb=128, state_emb=128, time_emb=128, cond_dim=512):
        super().__init__()
        self.meta = meta
        self.action_dim_flat = meta.horizon * meta.act_dim
        self.encoder = ObsGoalEncoder(meta, img_emb=img_emb, state_emb=state_emb, time_emb=time_emb, cond_dim=cond_dim)
        self.vnet = VelocityNet(self.action_dim_flat, cond_dim=cond_dim, hidden=1024)

    def forward(self, batch: dict, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.encoder(
            obs_image=batch["obs_image"],
            obs_state=batch["obs_state"],
            goal_image=batch["goal_image"],
            goal_state=batch["goal_state"],
            t=t,
        )
        return self.vnet(x_t, cond)

    @torch.no_grad()
    def sample(self, batch: dict, K: int = 1, seed: int | None = None) -> torch.Tensor:
        """
        Returns x0_hat (B, action_dim_flat)
        """
        device = batch["obs_state"].device
        B = batch["obs_state"].shape[0]
        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            x = torch.randn((B, self.action_dim_flat), device=device, generator=g)
        else:
            x = torch.randn((B, self.action_dim_flat), device=device)

        # integrate backward: t: 1 -> 0
        K = max(int(K), 1)
        dt = 1.0 / K
        for i in range(K):
            t = torch.full((B,), 1.0 - i * dt, device=device)
            v = self.forward(batch, x_t=x, t=t)
            x = x - dt * v
        return x

    def flow_matching_loss(self, batch: dict) -> torch.Tensor:
        """
        Flow matching / rectified flow training:
          x0 = expert action
          x1 = noise
          x_t = (1-t)*x0 + t*x1
          v* = x1 - x0
          loss = ||v_theta(x_t,t,cond) - v*||^2
        """
        x0 = batch["action"]  # (B, action_dim_flat)
        x1 = torch.randn_like(x0)
        B = x0.shape[0]
        t = torch.rand((B,), device=x0.device)
        t_expand = t[:, None]
        x_t = (1.0 - t_expand) * x0 + t_expand * x1
        v_star = x1 - x0
        v_pred = self.forward(batch, x_t=x_t, t=t)
        return F.mse_loss(v_pred, v_star)
2