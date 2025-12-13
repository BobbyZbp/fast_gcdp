import argparse
import torch
from torch.utils.data import DataLoader

from fgdp.data import TrajChunkDataset
from fgdp.model import RectifiedFlowPolicy
from fgdp.utils import to_device


def smoothness(action_flat: torch.Tensor, horizon: int, act_dim: int) -> torch.Tensor:
    # action_flat: (B, H*Da)
    a = action_flat.view(-1, horizon, act_dim)
    dif = a[:, 1:] - a[:, :-1]
    return (dif.pow(2).sum(dim=-1).mean(dim=-1))  # (B,)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--k", type=int, default=1)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = TrajChunkDataset(args.data)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    meta = ds.meta

    model = RectifiedFlowPolicy(meta=meta).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    mse_tot = 0.0
    sm_gt_tot = 0.0
    sm_pr_tot = 0.0
    n = 0

    for batch in loader:
        batch = to_device(batch, device)
        gt = batch["action"]  # (B, H*Da)
        pred = model.sample(batch, K=args.k)

        mse = (pred - gt).pow(2).mean(dim=-1)  # (B,)
        sm_gt = smoothness(gt, meta.horizon, meta.act_dim)
        sm_pr = smoothness(pred, meta.horizon, meta.act_dim)

        B = gt.shape[0]
        mse_tot += float(mse.mean().item()) * B
        sm_gt_tot += float(sm_gt.mean().item()) * B
        sm_pr_tot += float(sm_pr.mean().item()) * B
        n += B

    print(f"K={args.k}  offline_action_MSE={mse_tot/n:.6f}  smooth(gt)={sm_gt_tot/n:.6f}  smooth(pred)={sm_pr_tot/n:.6f}")


if __name__ == "__main__":
    main()
