from fgdp.fgdp_dataset import FGDPDataset
import argparse
import torch
from tqdm import tqdm

from fgdp.fgdp_dataset import FGDPDataset

# robomimic imports
from robomimic.utils.file_utils import policy_from_checkpoint


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-dataset", required=True)
    parser.add_argument("--dp-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # 1) Load expert observations
    # ------------------------------------------------------------------
    ds = FGDPDataset(args.expert_dataset)
    obs = ds.obs.to(device)
    print(f"Loaded expert obs: {obs.shape}")

    # ------------------------------------------------------------------
    # 2) Load robomimic Diffusion Policy (black-box)
    # ------------------------------------------------------------------
    print(f"Loading DP checkpoint: {args.dp_ckpt}")
    policy, _ = policy_from_checkpoint(
        ckpt_path=args.dp_ckpt,
        device=device,
        verbose=True,
    )
    policy.eval()

    # ------------------------------------------------------------------
    # 3) Run DP to generate teacher actions
    # ------------------------------------------------------------------
    teacher_actions = []

    for i in tqdm(range(0, len(obs), args.batch), desc="Generating DP actions"):
        batch_obs = obs[i : i + args.batch]

        # robomimic policy expects dict obs
        batch_obs_dict = {"obs": batch_obs}

        act = policy.get_action(batch_obs_dict)
        teacher_actions.append(act.cpu())

    teacher_actions = torch.cat(teacher_actions, dim=0)
    print(f"Generated teacher actions: {teacher_actions.shape}")

    # ------------------------------------------------------------------
    # 4) Save distilled dataset
    # ------------------------------------------------------------------
    torch.save(
        {
            "obs": ds.obs,
            "actions": teacher_actions,
        },
        args.out,
    )
    print(f"Saved teacher dataset to: {args.out}")


if __name__ == "__main__":
    main()
