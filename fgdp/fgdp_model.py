# fgd_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.fc(x)

class FGDPModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.t_embed = nn.Embedding(512, hidden)

        self.fc_in = nn.Linear(obs_dim + act_dim + hidden, hidden)
        self.blocks = nn.Sequential(
            MLPBlock(hidden),
            MLPBlock(hidden),
            MLPBlock(hidden),
        )
        self.fc_out = nn.Linear(hidden, act_dim)

    def forward(self, obs, noisy_act, t):
        t_emb = self.t_embed(t)
        x = torch.cat([obs, noisy_act, t_emb], dim=-1)
        h = self.fc_in(x)
        h = self.blocks(h)
        return self.fc_out(h)
# diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionSchedule:
    def __init__(self, timesteps=64, beta_start=1e-4, beta_end=0.02):
        self.timesteps = timesteps
        self.beta = torch.linspace(beta_start, beta_end, timesteps)
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def sample_noise(self, x):
        return torch.randn_like(x)

    def q_sample(self, x0, t, noise):
        a_hat = self.alpha_hat[t].view(-1, 1)
        return torch.sqrt(a_hat) * x0 + torch.sqrt(1 - a_hat) * noise
