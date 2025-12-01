# fgd_trainer.py
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from fgd_noise_schedule import NoiseScheduler

def split_dataset(obs, act, val_ratio=0.06):
    total = len(obs)
    val_n = int(total * val_ratio)
    return (obs[:-val_n], act[:-val_n]), (obs[-val_n:], act[-val_n:])

class FGDPTrainer:
    def __init__(
        self, model, obs, act, batch_size=256,
        timesteps=64, lr=3e-4, device="cpu"
    ):
        self.device = device
        self.model = model.to(device)
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.mse = nn.MSELoss()
        self.scheduler = NoiseScheduler(timesteps=timesteps)
        self.timesteps = timesteps

        (obs_t, act_t), (obs_v, act_v) = split_dataset(obs, act)

        self.train_loader = DataLoader(
            TensorDataset(obs_t, act_t),
            batch_size=batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            TensorDataset(obs_v, act_v),
            batch_size=batch_size, shuffle=False
        )

    def train(self, epochs, save_dir="fgdp_models"):
        import os
        os.makedirs(save_dir, exist_ok=True)

        best = 999

        for e in range(1, epochs + 1):
            self.model.train()
            total = 0

            for obs, act in self.train_loader:
                obs, act = obs.to(self.device), act.to(self.device)

                # sample timestep
                t = torch.randint(
                    low=0, high=self.timesteps,
                    size=(len(obs),), device=self.device
                )

                noise = torch.randn_like(act)
                noisy = self.scheduler.add_noise(act, t, noise)

                pred = self.model(obs, noisy, t)
                loss = self.mse(pred, noise)

                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

                total += loss.item() * len(obs)

            train_loss = total / len(self.train_loader.dataset)
            val_loss = self.validate()

            print(f"[Epoch {e:04d}] train={train_loss:.6f} | val={val_loss:.6f}")

            if e % 20 == 0:
                torch.save(self.model.state_dict(), f"{save_dir}/fgdp_epoch_{e}.pth")

            if val_loss < best:
                best = val_loss
                torch.save(self.model.state_dict(), f"{save_dir}/fgdp_best.pth")
                print("  ↳ New best model!")

    def validate(self):
        self.model.eval()
        total = 0
        with torch.no_grad():
            for obs, act in self.val_loader:
                obs, act = obs.to(self.device), act.to(self.device)
                t = torch.randint(0, self.timesteps, (len(obs),), device=self.device)
                noise = torch.randn_like(act)
                noisy = self.scheduler.add_noise(act, t, noise)
                pred = self.model(obs, noisy, t)
                total += nn.functional.mse_loss(pred, noise).item() * len(obs)
        return total / len(self.val_loader.dataset)
