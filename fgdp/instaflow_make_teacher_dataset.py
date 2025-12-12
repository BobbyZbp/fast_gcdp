import argparse
import torch
from tqdm import tqdm

from robomimic.utils.file_utils import policy_from_checkpoint
from robomimic.utils.dataset import SequenceDataset


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-hdf5", required=True)
    parser.add_argument("--dp-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    device = torch.device(args.device)

    # --------------------------------------------------
    # 1) Load robomimic dataset (low_dim obs)
    # --------------------------------------------------
    ds = SequenceDataset(
        hdf5_path=args.dataset_hdf5,
        obs_keys=[
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object",
        ],
        action_keys=["actions"],
        action_config=dict(),
        dataset_keys=[],
        frame_stack=1,
        seq_length=1,
        pad_frame_stack=False,
        pad_seq_length=False,
        load_next_obs=False,
    )

    obs_list = []
    for i in range(len(ds)):
        obs = ds[i]["obs"]
        obs_vec = torch.cat([obs[k] for k in obs], dim=-1)
        obs_list.append(obs_vec)

    obs = torch.stack(obs_list).to(device)
    print(f"Loaded obs from hdf5: {obs.shape}")

    # --------------------------------------------------
    # 2) Load robomimic DP (black-box)
    # --------------------------------------------------
    print(f"Loading DP checkpoint: {args.dp_ckpt}")
    policy, _ = policy_from_checkpoint(
        ckpt_path=args.dp_ckpt,
        device=device,
        verbose=True,
    )
    policy.eval()

    # --------------------------------------------------
    # 3) Generate teacher actions
    # --------------------------------------------------
    actions = []
    for i in tqdm(range(0, len(obs), args.batch), desc="Generating DP actions"):
        batch_obs = obs[i : i + args.batch]
        batch_obs_dict = {"obs": batch_obs}
        act = policy.get_action(batch_obs_dict)
        actions.append(act.cpu())

    actions = torch.cat(actions, dim=0)
    print(f"Generated teacher actions: {actions.shape}")

    # --------------------------------------------------
    # 4) Save teacher dataset
    # --------------------------------------------------
    torch.save(
        {
            "obs": obs.cpu(),
            "actions": actions,
        },
        args.out,
    )
    print(f"Saved teacher dataset to: {args.out}")


if __name__ == "__main__":
    main()
