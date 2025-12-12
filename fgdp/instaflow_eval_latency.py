import torch
import time
import argparse
from instaflow_model import InstaFlowModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--K", type=int, default=1)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data = torch.load(args.dataset, map_location="cpu")
    obs = data["obs"][:1].to(args.device)

    model = InstaFlowModel(obs.shape[1], data["actions"].shape[1]).to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model.eval()

    for _ in range(50):
        model.sample(obs, K=args.K)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(args.iters):
        model.sample(obs, K=args.K)
    torch.cuda.synchronize()

    print(f"K={args.K} latency = {(time.time()-t0)/args.iters*1000:.3f} ms")


if __name__ == "__main__":
    main()
