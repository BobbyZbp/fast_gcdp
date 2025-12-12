import math
import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device) * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class InstaFlowModel(nn.Module):
    """
    Rectified-flow / InstaFlow velocity field.
    """

    def __init__(self, obs_dim, act_dim, hidden=256, depth=4, t_dim=64):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.t_dim = t_dim

        in_dim = obs_dim + act_dim + t_dim
        layers = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs, x_t, t):
        if t.ndim == 1:
            t = t.unsqueeze(1)
        te = timestep_embedding(t.squeeze(1), self.t_dim)
        h = torch.cat([obs, x_t, te], dim=-1)
        return self.net(h)

    @torch.no_grad()
    def sample(self, obs, K=1):
        """
        K-step refinement.
        K=1 -> standard InstaFlow.
        """
        B = obs.shape[0]
        x = torch.randn(B, self.act_dim, device=obs.device)

        if K == 1:
            t0 = torch.zeros(B, device=obs.device)
            return x + self.forward(obs, x, t0)

        for k in range(K):
            t = torch.full((B,), k / (K - 1), device=obs.device)
            v = self.forward(obs, x, t)
            x = x + v / K
        return x
