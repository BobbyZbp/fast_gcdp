import argparse
import os
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/dummy.pt")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--obs_state_dim", type=int, default=19)
    ap.add_argument("--goal_state_dim", type=int, default=19)
    ap.add_argument("--act_dim", type=int, default=7)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--img_h", type=int, default=64)
    ap.add_argument("--img_w", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    N = args.n
    Ds = args.obs_state_dim
    Dg = args.goal_state_dim

    obs_state = torch.randn(N, Ds)
    goal_state = torch.randn(N, Dg)

    # make images: encode goal in a very simple way to make image path "not useless"
    obs_image = torch.randint(0, 256, (N, args.img_h, args.img_w, 3), dtype=torch.uint8)
    goal_image = torch.zeros((N, args.img_h, args.img_w, 3), dtype=torch.uint8)
    g_scalar = (goal_state[:, 0].tanh() * 127 + 128).clamp(0, 255).to(torch.uint8)  # (N,)
    goal_image[:] = g_scalar[:, None, None, None]

    # synthetic action chunk depends on obs + goal (linear), plus small noise
    W1 = torch.randn(Ds, args.horizon * args.act_dim) * 0.2
    W2 = torch.randn(Dg, args.horizon * args.act_dim) * 0.2
    action_flat = obs_state @ W1 + goal_state @ W2 + 0.05 * torch.randn(N, args.horizon * args.act_dim)
    actions = action_flat.view(N, args.horizon, args.act_dim)

    meta = dict(
        obs_state_dim=Ds,
        goal_state_dim=Dg,
        act_dim=args.act_dim,
        horizon=args.horizon,
        img_h=args.img_h,
        img_w=args.img_w,
    )
    torch.save(
        dict(
            meta=meta,
            obs_state=obs_state,
            goal_state=goal_state,
            obs_image=obs_image,
            goal_image=goal_image,
            actions=actions,
        ),
        args.out,
    )
    print(f"Saved dummy dataset to {args.out}  (N={N})")


if __name__ == "__main__":
    main()
