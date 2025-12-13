import math
import os
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


class SinusoidalTimeEmbedding(nn.Module):
    """
    t in [0,1] -> embedding (B, dim)
    """
    def __init__(self, dim: int = 128):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,)
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(1000.0), half, device=device)
        )  # (half,)
        args = t[:, None] * freqs[None, :] * 2 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


@dataclass
class Meta:
    obs_state_dim: int
    goal_state_dim: int
    act_dim: int
    horizon: int
    img_h: int
    img_w: int
