import argparse
import time
import torch

from fgdp.data import TrajChunkDataset
from fgdp.model import RectifiedFlowPolicy
from fgdp.utils import to_device


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ds = TrajChunkDataset(args.data)
    meta = ds.meta

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = RectifiedFlowPolicy(meta=meta).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    # take one batch
    batch = {k: ds[0][k].unsqueeze(0) for k in ds[0].keys()}
    for k in list(batch.keys()):
        if k in ("obs_image", "goal_image"):
            batch[k] = batch[k].repeat(args.batch, 1, 1, 1)
        else:
            batch[k] = batch[k].repeat(args.batch, 1)
    batch = to_device(batch, device)

    # warmup
    for _ in range(50):
        _ = model.sample(batch, K=args.k)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(args.iters):
        _ = model.sample(batch, K=args.k)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    avg_ms = (t1 - t0) * 1000.0 / args.iters
    print(f"batch={args.batch}  K={args.k}  avg_latency={avg_ms:.3f} ms/iter")


if __name__ == "__main__":
    main()
