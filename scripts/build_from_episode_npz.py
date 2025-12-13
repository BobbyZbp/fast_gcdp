import argparse
import os
import glob
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--future_goal", action="store_true", help="if set, sample goal from a random future step instead of final")
    ap.add_argument("--min_future", type=int, default=5)
    ap.add_argument("--img_h", type=int, default=64)
    ap.add_argument("--img_w", type=int, default=64)
    args = ap.parse_args()

    eps = sorted(glob.glob(os.path.join(args.episodes_dir, "*.npz")))
    assert len(eps) > 0, f"no npz in {args.episodes_dir}"

    obs_states, goal_states, obs_images, goal_images, actions = [], [], [], [], []

    for p in eps:
        z = np.load(p, allow_pickle=False)
        obs_state = z["obs_state"].astype(np.float32)          # (T, Ds)
        act = z["actions"].astype(np.float32)                 # (T, Da)
        T, Ds = obs_state.shape
        Da = act.shape[-1]

        has_img = "obs_image" in z
        if has_img:
            img = z["obs_image"].astype(np.uint8)             # (T,H,W,3)
            H, W = img.shape[1], img.shape[2]
        else:
            H, W = args.img_h, args.img_w
            img = np.zeros((T, H, W, 3), dtype=np.uint8)

        for t in range(0, T - args.horizon):
            if args.future_goal:
                lo = min(t + args.min_future, T - 1)
                if lo >= T:
                    tg = T - 1
                else:
                    tg = np.random.randint(lo, T)
            else:
                tg = T - 1

            obs_states.append(obs_state[t])
            goal_states.append(obs_state[tg])        # simplest: goal_state = future state
            obs_images.append(img[t])
            goal_images.append(img[tg])

            a_chunk = act[t : t + args.horizon]      # (H,Da)
            actions.append(a_chunk)

    obs_state_t = torch.from_numpy(np.stack(obs_states, 0))
    goal_state_t = torch.from_numpy(np.stack(goal_states, 0))
    obs_image_t = torch.from_numpy(np.stack(obs_images, 0))
    goal_image_t = torch.from_numpy(np.stack(goal_images, 0))
    actions_t = torch.from_numpy(np.stack(actions, 0))

    meta = dict(
        obs_state_dim=int(obs_state_t.shape[-1]),
        goal_state_dim=int(goal_state_t.shape[-1]),
        act_dim=int(actions_t.shape[-1]),
        horizon=int(actions_t.shape[1]),
        img_h=int(obs_image_t.shape[1]),
        img_w=int(obs_image_t.shape[2]),
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        dict(
            meta=meta,
            obs_state=obs_state_t,
            goal_state=goal_state_t,
            obs_image=obs_image_t,
            goal_image=goal_image_t,
            actions=actions_t,
        ),
        args.out,
    )
    print(f"Saved dataset: {args.out}")
    print(f"Samples: {obs_state_t.shape[0]}  Ds={meta['obs_state_dim']}  Da={meta['act_dim']}  H={meta['horizon']}")


if __name__ == "__main__":
    main()
