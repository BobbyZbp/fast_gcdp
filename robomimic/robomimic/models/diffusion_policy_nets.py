"""
Build low-dim tensor dataset for FGDP from robomimic Lift hdf5.

This script:
  * Loads the robomimic SequenceDataset
  * Extracts (obs_t, action_t) pairs for each timestep
  * Saves a compact torch tensor file to fgdp_data/fgd_dataset.pt
"""

import os

import numpy as np
import torch
from tqdm import tqdm

from robomimic.utils.dataset import SequenceDataset


HDF5_PATH = "/home/jupyter/fast_gcdp/robomimic/datasets/lift/ph/low_dim_v15.hdf5"
SAVE_PATH = "fgdp_data/fgd_dataset.pt"


def build_fgd_dataset(hdf5_path: str = HDF5_PATH, save_path: str = SAVE_PATH):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"Loading dataset: {hdf5_path}")
    dataset = SequenceDataset(
        hdf5_path=hdf5_path,
        obs_keys=[
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object",
        ],
        dataset_keys=["actions"],
        action_keys=["actions"],
        action_config=None,  # rely on dataset defaults
        load_next_obs=False,
        frame_stack=1,
    )

    obs_list = []
    act_list = []

    print("Extracting (obs_t, act_t)...")
    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        obs_dict = sample["obs"]  # dict of components

        obs_vecs = []
        for key in ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]:
            v = obs_dict[key]
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            obs_vecs.append(v)
        obs = np.concatenate(obs_vecs, axis=-1)

        act = np.asarray(sample["actions"], dtype=np.float32)
        if act.ndim == 2 and act.shape[0] == 1:
            act = act[0]
        act = act.reshape(-1)

        obs_list.append(torch.from_numpy(obs))
        act_list.append(torch.from_numpy(act))

    obs_tensor = torch.stack(obs_list, dim=0)
    act_tensor = torch.stack(act_list, dim=0)

    print(f"obs_tensor: {obs_tensor.shape}")
    print(f"act_tensor: {act_tensor.shape}")

    torch.save({"obs": obs_tensor, "actions": act_tensor}, save_path)
    print(f"Saved FGD dataset to: {save_path}")


if __name__ == "__main__":
    build_fgd_dataset()
