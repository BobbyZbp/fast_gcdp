import os
from typing import Tuple

import torch
from torch.utils.data import Dataset, random_split


class FGDPDataset(Dataset):
    """
    Simple tensor dataset for (obs, action) pairs.
    Expected file format: torch.save({"obs": obs_tensor, "actions": act_tensor}, path)
    """

    def __init__(self, tensor_path: str):
        if not os.path.exists(tensor_path):
            raise FileNotFoundError(f"FGD tensor dataset not found: {tensor_path}")
        data = torch.load(tensor_path)
        self.obs = data["obs"].float()
        self.actions = data["actions"].float()
        assert self.obs.shape[0] == self.actions.shape[0], "obs and actions must have same length"

    def __len__(self) -> int:
        return self.obs.shape[0]

    def __getitem__(self, idx: int):
        return self.obs[idx], self.actions[idx]


def split_dataset(
    dataset: Dataset,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:
    n = len(dataset)
    n_val = int(n * val_ratio)
    n_train = n - n_val
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)
    return train_ds, val_ds
