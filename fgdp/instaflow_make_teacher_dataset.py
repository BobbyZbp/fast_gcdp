import torch
import argparse
from fgdp_model import FGDPModel
from fgdp_dataset import FGDPDataset


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-dataset", required=True)
    parser.add_argument("--dp-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    base_ds = FGDPDataset(args.expert_dataset)
    obs = base_ds.obs.to(args.device)

    # teacher = FGDPModel(base_ds.obs_dim, base_ds.act_dim).to(args.device)
    obs_dim = base_ds.obs.shape[1]
    act_dim = base_ds.actions.shape[1]
    teacher = FGDPModel(obs_dim, act_dim).to(args.device)

    teacher.load_state_dict(torch.load(args.dp_ckpt, map_location=args.device))
    teacher.eval()

    outs = []
    for i in range(0, len(obs), args.batch):
        outs.append(teacher(obs[i : i + args.batch]).cpu())

    teacher_actions = torch.cat(outs, dim=0)
    torch.save(
        {"obs": base_ds.obs, "actions": teacher_actions},
        args.out,
    )
    print(f"Saved teacher dataset to {args.out}")


if __name__ == "__main__":
    main()
