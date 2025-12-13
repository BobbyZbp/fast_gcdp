import argparse
import os
import time
import torch
from torch.utils.data import DataLoader, random_split

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x

from fgdp.data import TrajChunkDataset
from fgdp.model import RectifiedFlowPolicy
from fgdp.utils import set_seed, to_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--run_dir", type=str, default="runs/exp0")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--img_emb", type=int, default=128)
    ap.add_argument("--state_emb", type=int, default=128)
    ap.add_argument("--time_emb", type=int, default=128)
    ap.add_argument("--cond_dim", type=int, default=512)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    ds = TrajChunkDataset(args.data)
    n_val = int(len(ds) * args.val_ratio)
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = RectifiedFlowPolicy(
        meta=ds.meta,
        img_emb=args.img_emb,
        state_emb=args.state_emb,
        time_emb=args.time_emb,
        cond_dim=args.cond_dim,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def run_val():
        model.eval()
        tot = 0.0
        n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                loss = model.flow_matching_loss(batch)
                tot += float(loss.item()) * batch["action"].shape[0]
                n += batch["action"].shape[0]
        return tot / max(n, 1)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        n = 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            batch = to_device(batch, device)
            loss = model.flow_matching_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * batch["action"].shape[0]
            n += batch["action"].shape[0]

        train_loss = tot / max(n, 1)
        val_loss = run_val()

        print(f"[epoch {epoch:03d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
        torch.save(
            dict(
                epoch=epoch,
                meta=ds.meta.__dict__,
                model_state=model.state_dict(),
                args=vars(args),
            ),
            ckpt_path,
        )

    print(f"Done. Checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
