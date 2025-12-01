# build_fgd_dataset.py
import torch
from tqdm import tqdm
from robomimic.utils.dataset import SequenceDataset

OBS_KEYS = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]

def build_dataset(hdf5_path, save_path="fgdp_dataset.pt"):
    print("Loading robomimic dataset:", hdf5_path)

    dataset = SequenceDataset(
        hdf5_path=hdf5_path,
        obs_keys=OBS_KEYS,
        action_keys=["actions"],
        dataset_keys=["actions"],
        frame_stack=1,
        load_next_obs=False,
        action_config={},        # disable normalization
    )

    obs_list, act_list = [], []

    for i in tqdm(range(len(dataset)), desc="Extracting (obs, act) pairs"):
        d = dataset[i]
        obs = d["obs"]
        act = d["actions"][0]
        obs_list.append(obs)
        act_list.append(act)

    obs = torch.tensor(obs_list, dtype=torch.float32)
    act = torch.tensor(act_list, dtype=torch.float32)

    torch.save({"obs": obs, "act": act}, save_path)

    print("Saved:", save_path)
    print("obs:", obs.shape, "| act:", act.shape)


if __name__ == "__main__":
    build_dataset(
        "/home/jupyter/fast_gcdp/robomimic/datasets/lift/ph/low_dim_v15.hdf5",
        "fgdp_dataset.pt",
    )
