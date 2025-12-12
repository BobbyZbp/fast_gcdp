import torch
import argparse
from instaflow_model import InstaFlowModel


def load_dataset(path):
    d = torch.load(path, map_location="cpu")
    return d["obs"].float(), d["actions"].float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--K", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    obs, act = load_dataset(args.dataset)
    obs = obs.to(args.device)
    act = act.to(args.device)

    model = InstaFlowModel(obs.shape[1], act.shape[1]).to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    pred = model.sample(obs, K=args.K)
    mse = torch.mean((pred - act) ** 2).item()
    print(f"K={args.K}  MSE={mse:.6f}")


if __name__ == "__main__":
    main()
