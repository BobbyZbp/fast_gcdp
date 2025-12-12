import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class InstaFlowTrainer:
    def __init__(self, model, obs, act, device="cuda", batch_size=256, lr=3e-4):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda"))

        ds = TensorDataset(obs, act)
        self.loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    def rectified_flow_loss(self, obs, target):
        B = obs.shape[0]
        x0 = torch.randn_like(target)
        t = torch.rand(B, device=obs.device)
        x_t = (1 - t).unsqueeze(1) * x0 + t.unsqueeze(1) * target
        v_target = target - x0
        v_pred = self.model(obs, x_t, t)
        return torch.mean((v_pred - v_target) ** 2)

    def train(self, epochs, save_dir, name="instaflow"):
        os.makedirs(save_dir, exist_ok=True)
        best = float("inf")

        for ep in range(1, epochs + 1):
            self.model.train()
            total = 0.0
            for obs, act in tqdm(self.loader, desc=f"[{name}] epoch {ep}", leave=False):
                obs = obs.to(self.device)
                act = act.to(self.device)

                self.opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
                    loss = self.rectified_flow_loss(obs, act)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.opt)
                self.scaler.update()

                total += loss.item() * obs.size(0)

            avg = total / len(self.loader.dataset)
            print(f"[{name}] epoch {ep} loss={avg:.6f}")

            if avg < best:
                best = avg
                torch.save(
                    self.model.state_dict(),
                    os.path.join(save_dir, f"{name}_best.pth"),
                )
