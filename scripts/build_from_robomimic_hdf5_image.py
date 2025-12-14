import argparse
import os
import random
from typing import List, Optional

import numpy as np
import torch
import h5py


def _pick_image_key(obs_keys: List[str], preferred: Optional[str]) -> Optional[str]:
    if preferred is not None and preferred in obs_keys:
        return preferred
    # common robomimic keys
    for k in ["agentview_image", "robot0_eye_in_hand_image", "front_image"]:
        if k in obs_keys:
            return k
    # fallback: any key containing "image"
    for k in obs_keys:
        if "image" in k:
            return k
    return None


def _state_keys(obs_grp: h5py.Group, exclude_image=True) -> List[str]:
    keys = list(obs_grp.keys())
    out = []
    for k in keys:
        if exclude_image and ("image" in k):
            continue
        arr = obs_grp[k]
        # We want per-timestep vectors: (T, D) or (T,)
        if isinstance(arr, h5py.Dataset) and arr.ndim >= 1:
            out.append(k)
    return sorted(out)


def _read_state(obs_grp: h5py.Group, keys: List[str]) -> np.ndarray:
    parts = []
    for k in keys:
        x = obs_grp[k][:]
        if x.ndim == 1:
            x = x[:, None]
        elif x.ndim > 2:
            # flatten per timestep
            x = x.reshape(x.shape[0], -1)
        parts.append(x.astype(np.float32))
    return np.concatenate(parts, axis=1) if len(parts) > 0 else None


def _parse_image_keys(s: Optional[str]) -> Optional[List[str]]:
    if s is None:
        return None
    keys = [x.strip() for x in s.split(",") if x.strip()]
    return keys if len(keys) > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--future_goal", action="store_true")
    ap.add_argument("--min_future", type=int, default=5)
    ap.add_argument("--max_demos", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1, help="sample every k timesteps to reduce size")
    ap.add_argument("--image_key", type=str, default=None, help="single cam fallback (e.g., agentview_image)")
    ap.add_argument(
        "--image_keys",
        type=str,
        default=None,
        help="comma-separated multi-cam keys, e.g. agentview_image,robot0_eye_in_hand_image",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    assert os.path.exists(args.hdf5), f"Not found: {args.hdf5}"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    obs_states, goal_states, obs_images, goal_images, actions = [], [], [], [], []

    with h5py.File(args.hdf5, "r") as f:
        assert "data" in f, "Expected top-level group 'data' in robomimic hdf5"
        demos = list(f["data"].keys())
        demos = sorted(demos)[: args.max_demos]
        assert len(demos) > 0, "No demos found under hdf5['data']"

        # inspect keys from first demo
        demo0 = f["data"][demos[0]]
        assert "obs" in demo0, "Expected demo group to contain 'obs'"
        obs0 = demo0["obs"]
        obs_keys = list(obs0.keys())

        # --- image key selection ---
        requested_keys = _parse_image_keys(args.image_keys)
        if requested_keys is not None:
            for k in requested_keys:
                assert k in obs_keys, f"Requested image key '{k}' not found in obs keys: {obs_keys}"
            img_keys = requested_keys
        else:
            img_key = _pick_image_key(obs_keys, args.image_key)
            img_keys = [img_key] if img_key is not None else []

        st_keys = _state_keys(obs0, exclude_image=True)

        print(f"[info] demos={len(demos)}")
        print(f"[info] picked image keys: {img_keys}")
        print(f"[info] state keys ({len(st_keys)}): {st_keys[:10]}{'...' if len(st_keys)>10 else ''}")

        for name in demos:
            g = f["data"][name]
            obs = g["obs"]
            act = g["actions"][:]  # (T, Da)
            T = act.shape[0]
            if T <= args.horizon + 1:
                continue

            st = _read_state(obs, st_keys)  # (T, Ds)
            if st is None:
                raise RuntimeError("No usable state keys found in obs group.")

            # --- read images ---
            if len(img_keys) > 0:
                imgs = []
                for k in img_keys:
                    x = obs[k][:]  # (T,H,W,3)
                    if x.dtype != np.uint8:
                        x = np.clip(x, 0, 255).astype(np.uint8)
                    imgs.append(x)
                # imgs: list of (T,H,W,3)
            else:
                # no images available -> fill zeros
                imgs = [np.zeros((T, 64, 64, 3), dtype=np.uint8)]

            for t in range(0, T - args.horizon, args.stride):
                if args.future_goal:
                    lo = min(t + args.min_future, T - 1)
                    tg = (T - 1) if lo >= T else np.random.randint(lo, T)
                else:
                    tg = T - 1

                obs_states.append(st[t])
                goal_states.append(st[tg])

                if len(imgs) == 1:
                    # (H,W,3)
                    obs_images.append(imgs[0][t])
                    goal_images.append(imgs[0][tg])
                else:
                    # (CAMS,H,W,3)
                    obs_images.append(np.stack([im[t] for im in imgs], axis=0))
                    goal_images.append(np.stack([im[tg] for im in imgs], axis=0))

                actions.append(act[t : t + args.horizon])

    obs_state_t = torch.from_numpy(np.stack(obs_states, 0)).float()
    goal_state_t = torch.from_numpy(np.stack(goal_states, 0)).float()
    obs_image_t = torch.from_numpy(np.stack(obs_images, 0)).to(torch.uint8)
    goal_image_t = torch.from_numpy(np.stack(goal_images, 0)).to(torch.uint8)
    actions_t = torch.from_numpy(np.stack(actions, 0)).float()

    meta = dict(
        obs_state_dim=int(obs_state_t.shape[-1]),
        goal_state_dim=int(goal_state_t.shape[-1]),
        act_dim=int(actions_t.shape[-1]),
        horizon=int(actions_t.shape[1]),
        img_h=int(obs_image_t.shape[-3]),  # works for (N,H,W,3) and (N,C,H,W,3)
        img_w=int(obs_image_t.shape[-2]),
        num_cams=int(obs_image_t.shape[1]) if obs_image_t.ndim == 5 else 1,
        image_keys=img_keys,
    )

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
    print(f"[done] wrote {args.out}")
    print(
        f"[done] samples={obs_state_t.shape[0]}  Ds={meta['obs_state_dim']}  "
        f"Da={meta['act_dim']}  H={meta['horizon']}  cams={meta['num_cams']}"
    )


if __name__ == "__main__":
    main()
