from __future__ import annotations

from typing import Dict, Tuple
import torch
from torch.utils.data import Dataset

from .utils import Meta


def load_pt_dataset(path: str) -> Tuple[Meta, Dict[str, torch.Tensor]]:
    d = torch.load(path, map_location="cpu")

    # Backward compat: if someone only has {'obs': (N,D), 'actions': (N,Da)} like your old pt
    if "meta" not in d and "obs" in d and "actions" in d and d["actions"].dim() == 2:
        obs = d["obs"].float()
        actions = d["actions"].float()
        N, Ds = obs.shape
        act_dim = actions.shape[-1]
        horizon = 1
        meta = Meta(obs_state_dim=Ds, goal_state_dim=Ds, act_dim=act_dim, horizon=horizon, img_h=64, img_w=64)
        # fill zeros for goal/image
        d2 = {
            "obs_state": obs,
            "goal_state": torch.zeros((N, Ds), dtype=torch.float32),
            "obs_image": torch.zeros((N, meta.img_h, meta.img_w, 3), dtype=torch.uint8),
            "goal_image": torch.zeros((N, meta.img_h, meta.img_w, 3), dtype=torch.uint8),
            "actions": actions[:, None, :],  # (N,1,Da)
        }
        return meta, d2

    m = d["meta"]
    meta = Meta(
        obs_state_dim=int(m["obs_state_dim"]),
        goal_state_dim=int(m["goal_state_dim"]),
        act_dim=int(m["act_dim"]),
        horizon=int(m["horizon"]),
        img_h=int(m["img_h"]),
        img_w=int(m["img_w"]),
    )
    tensors = {
        "obs_state": d["obs_state"].float(),
        "goal_state": d["goal_state"].float(),
        "obs_image": d["obs_image"].to(torch.uint8),
        "goal_image": d["goal_image"].to(torch.uint8),
        "actions": d["actions"].float(),
    }
    return meta, tensors


class TrajChunkDataset(Dataset):
    """
    Each item is a *sample*:
      obs_state: (Ds,)
      goal_state: (Dg,)
      obs_image: (3,H,W) float in [0,1]
      goal_image: (3,H,W) float in [0,1]
      action: (horizon*act_dim,)
    """
    def __init__(self, pt_path: str):
        self.meta, self.tensors = load_pt_dataset(pt_path)
        self.N = self.tensors["obs_state"].shape[0]

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        meta = self.meta
        obs_state = self.tensors["obs_state"][idx]  # (Ds,)
        goal_state = self.tensors["goal_state"][idx]  # (Dg,)

        obs_img = self.tensors["obs_image"][idx]  # (H,W,3) uint8
        goal_img = self.tensors["goal_image"][idx]

        # uint8 -> float, HWC -> CHW
        obs_img = obs_img.float().permute(2, 0, 1) / 255.0
        goal_img = goal_img.float().permute(2, 0, 1) / 255.0

        actions = self.tensors["actions"][idx]  # (horizon, act_dim)
        action_flat = actions.reshape(meta.horizon * meta.act_dim)

        return {
            "obs_state": obs_state,
            "goal_state": goal_state,
            "obs_image": obs_img,
            "goal_image": goal_img,
            "action": action_flat,
        }
