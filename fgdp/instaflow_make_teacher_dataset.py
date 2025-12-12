import argparse
import h5py
import numpy as np
import torch
from tqdm import tqdm

from robomimic.utils.file_utils import policy_from_checkpoint


OBS_KEYS = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]


def load_all_lowdim_obs(hdf5_path: str):
    """
    Returns:
      obs_by_key: dict key -> np.ndarray of shape [N, dim]
    """
    obs_by_key = {k: [] for k in OBS_KEYS}

    with h5py.File(hdf5_path, "r") as f:
        data_grp = f["data"]
        demos = sorted(list(data_grp.keys()))
        for demo in tqdm(demos, desc="Reading hdf5 demos"):
            g = data_grp[demo]
            og = g["obs"]
            # each og[k] is [T, dim]
            for k in OBS_KEYS:
                obs_by_key[k].append(og[k][()].astype(np.float32))

    # concat across demos on time axis
    for k in OBS_KEYS:
        obs_by_key[k] = np.concatenate(obs_by_key[k], axis=0)  # [N, dim]
    return obs_by_key


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-hdf5", required=True)
    parser.add_argument("--dp-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    device = torch.device(args.device)

    # 1) Load obs from hdf5 (exact robomimic keys)
    obs_np = load_all_lowdim_obs(args.dataset_hdf5)
    N = obs_np[OBS_KEYS[0]].shape[0]
    obs_dim = sum(obs_np[k].shape[1] for k in OBS_KEYS)
    print(f"Loaded obs: N={N}, obs_dim={obs_dim}")

    # 2) Load DP policy (robomimic)
    print(f"Loading DP checkpoint: {args.dp_ckpt}")
    policy, _ = policy_from_checkpoint(
        ckpt_path=args.dp_ckpt,
        device=device,
        verbose=True,
    )
    policy.eval()

    # 3) Generate actions
    out_obs = []
    out_act = []

    for i in tqdm(range(0, N, args.batch), desc="Generating DP actions"):
        j = min(i + args.batch, N)
        batch_obs_dict = {k: obs_np[k][i:j] for k in OBS_KEYS}  # numpy arrays

        act = policy.get_action(batch_obs_dict)
        # act might be np or torch depending on robomimic version
        if isinstance(act, np.ndarray):
            act_t = torch.from_numpy(act).float()
        else:
            act_t = act.detach().cpu().float()

        obs_vec = np.concatenate([batch_obs_dict[k] for k in OBS_KEYS], axis=-1)
        obs_t = torch.from_numpy(obs_vec).float()

        out_obs.append(obs_t)
        out_act.append(act_t)

    out_obs = torch.cat(out_obs, dim=0)
    out_act = torch.cat(out_act, dim=0)
    print(f"Teacher dataset shapes: obs={out_obs.shape}, actions={out_act.shape}")

    # 4) Save
    torch.save({"obs": out_obs, "actions": out_act}, args.out)
    print(f"Saved teacher dataset to: {args.out}")


if __name__ == "__main__":
    main()
