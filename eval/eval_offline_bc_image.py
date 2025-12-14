#!/usr/bin/env python3
"""
Offline eval for diffusion_policy *image* checkpoints on an InstaFlow-style .pt file.

Expected .pt format (dict):
  - meta: dict with (optional) horizon, act_dim, n_obs_steps
  - obs_state: (N, obs_state_dim) float32/float
  - obs_image: one of:
      * (N, H, W, 3) uint8/float
      * (N, H, W, 6) uint8/float  (two cams concatenated in channel)
      * (N, 2, H, W, 3) uint8/float (two cams)
  - actions: (N, horizon, act_dim) float32/float

What we compute:
  - K={k} offline_action_MSE = mean over samples of mean((pred - gt)^2 over horizon*act_dim)
  - smooth(gt), smooth(pred) = mean_t sum_dim (a[t+1]-a[t])^2 averaged over horizon-1 then batch
  - latency stats for policy.predict_action forward pass only
"""

import os
import sys
import time
import json
import argparse
import pathlib
import numpy as np
import torch

# -----------------------------------------------------------------------------
# Robust import path setup
# -----------------------------------------------------------------------------
def _ensure_diffusion_policy_importable():
    """
    Make diffusion_policy importable even if PYTHONPATH isn't set perfectly.
    We try:
      - if already importable, do nothing
      - else add:
          <fast_gcdp_root>/diffusion_policy
          <fast_gcdp_root>/diffusion_policy/diffusion_policy
    based on this script location.
    """
    try:
        import diffusion_policy  # noqa: F401
        return
    except Exception:
        pass

    here = pathlib.Path(__file__).resolve()
    # typical: /home/yunting/fast_gcdp/eval/eval_offline_dp_image.py
    # so root likely /home/yunting/fast_gcdp
    root = here.parents[1]
    cand1 = root / "diffusion_policy"
    cand2 = root / "diffusion_policy" / "diffusion_policy"

    for p in [cand1, cand2]:
        if p.exists():
            sys.path.insert(0, str(p))

    # retry (let it raise if still fails)
    import diffusion_policy  # noqa: F401


_ensure_diffusion_policy_importable()

import dill
import hydra
import wandb
from omegaconf import OmegaConf, ListConfig
from diffusion_policy.workspace.base_workspace import BaseWorkspace


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def smoothness(action_flat: torch.Tensor, horizon: int, act_dim: int) -> torch.Tensor:
    # action_flat: (B, H*Da)
    a = action_flat.view(-1, horizon, act_dim)
    dif = a[:, 1:] - a[:, :-1]
    return dif.pow(2).sum(dim=-1).mean(dim=-1)  # (B,)


def _as_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    # float-like -> scale if in [0,1]
    mx = float(img.max()) if img.size else 0.0
    if mx <= 1.5:
        img = np.clip(img, 0.0, 1.0) * 255.0
    img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    return img


def _to_chw_uint8(img_hwc_or_chw: np.ndarray) -> np.ndarray:
    """
    Return contiguous uint8 CHW.
    Accepts:
      - HWC (H,W,C)
      - CHW (C,H,W)
    """
    img = _as_uint8(img_hwc_or_chw)
    if img.ndim != 3:
        raise ValueError(f"Expected 3D image, got shape {img.shape}")
    # HWC -> CHW
    if img.shape[-1] in (3, 6):
        img = np.transpose(img, (2, 0, 1))
    return np.ascontiguousarray(img)


def _normalize_obs_image(obs_image: torch.Tensor) -> np.ndarray:
    """
    Convert obs_image from .pt into a single image tensor per sample:
      - output: (N, C, H, W) uint8
    Supports input:
      - (N,H,W,3)
      - (N,H,W,6)
      - (N,2,H,W,3)  -> concat into (N,H,W,6)
    """
    img = obs_image
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    img = np.asarray(img)

    if img.ndim == 4:
        # (N,H,W,C)
        N, H, W, C = img.shape
        if C not in (3, 6):
            raise ValueError(f"obs_image has shape (N,H,W,C) with C={C}, expected 3 or 6")
        out = np.empty((N, C, H, W), dtype=np.uint8)
        for i in range(N):
            out[i] = _to_chw_uint8(img[i])
        return out

    if img.ndim == 5 and img.shape[1] == 2 and img.shape[-1] == 3:
        # (N,2,H,W,3) -> (N,H,W,6)
        N, two, H, W, three = img.shape
        out = np.empty((N, 6, H, W), dtype=np.uint8)
        for i in range(N):
            im0 = _to_chw_uint8(img[i, 0])  # (3,H,W)
            im1 = _to_chw_uint8(img[i, 1])  # (3,H,W)
            out[i] = np.concatenate([im0, im1], axis=0)  # (6,H,W)
        return out

    raise ValueError(f"Unrecognized obs_image shape: {img.shape}")


def load_pt(data_path: str):
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in .pt file, got {type(data)}")

    obs_state = data.get("obs_state")
    obs_image = data.get("obs_image")
    actions = data.get("actions")
    meta = data.get("meta", {})

    if obs_state is None:
        raise KeyError("Missing 'obs_state' in .pt")
    if obs_image is None:
        raise KeyError("Missing 'obs_image' in .pt")
    if actions is None:
        raise KeyError("Missing 'actions' in .pt")

    return obs_state, obs_image, actions, meta


# -----------------------------------------------------------------------------
# Critical: cfg compatibility patch for Hydra instantiation
# -----------------------------------------------------------------------------
def _disable_struct_recursively(node):
    """Disable OmegaConf struct mode on node and all children (so we can mutate)."""
    try:
        OmegaConf.set_struct(node, False)
    except Exception:
        pass

    if isinstance(node, DictConfig):
        for k in node.keys():
            try:
                _disable_struct_recursively(node[k])
            except Exception:
                pass
    elif isinstance(node, ListConfig):
        for i in range(len(node)):
            try:
                _disable_struct_recursively(node[i])
            except Exception:
                pass


def _list_str_to_modality_objs(lst):
    """
    Convert ["agentview_image", ...]  ->  [{"name": "...", "obs_randomizer_class": None}, ...]
    """
    out = []
    for name in list(lst):
        out.append(OmegaConf.create({
            "name": str(name),
            "obs_randomizer_class": None,
        }))
    return ListConfig(out)


def _patch_modalities_anywhere(node, path="cfg"):
    """
    Recursively patch any key containing 'modalit' whose value is a list of strings.
    Also patch dicts that contain such lists under arbitrary keys.
    """
    # DictConfig: iterate keys
    if isinstance(node, DictConfig):
        for k in list(node.keys()):
            try:
                v = node[k]
            except Exception:
                continue

            key_lower = str(k).lower()

            # Case A: node[k] is a list[str] and the key looks like modalities
            if ("modalit" in key_lower) and isinstance(v, ListConfig) and len(v) > 0 and isinstance(v[0], str):
                node[k] = _list_str_to_modality_objs(v)
                continue

            # Case B: node[k] is a dict and some of its values are list[str]
            # (e.g., modalities: {image: [...], low_dim: [...]})
            if ("modalit" in key_lower) and isinstance(v, DictConfig):
                for kk in list(v.keys()):
                    vv = v[kk]
                    if isinstance(vv, ListConfig) and len(vv) > 0 and isinstance(vv[0], str):
                        v[kk] = _list_str_to_modality_objs(vv)

            # recurse
            _patch_modalities_anywhere(v, path=f"{path}.{k}")

    # ListConfig: recurse into elements
    elif isinstance(node, ListConfig):
        for i in range(len(node)):
            _patch_modalities_anywhere(node[i], path=f"{path}[{i}]")


def _fix_modalities_in_cfg(cfg):
    """
    Fixes:
      AttributeError: 'str' object has no attribute 'obs_randomizer_class'

    We patch *any* list-of-strings field whose key contains 'modalit' inside cfg.policy,
    no matter how deeply nested.
    """
    _disable_struct_recursively(cfg)

    # Only patch inside cfg.policy to avoid accidentally converting unrelated string lists.
    try:
        pol = cfg.policy
    except Exception:
        return cfg

    _patch_modalities_anywhere(pol, path="cfg.policy")
    return cfg


def load_diffusion_policy(checkpoint_path: str, device: torch.device):
    print(f"[load] Loading: {checkpoint_path}")
    payload = torch.load(open(checkpoint_path, "rb"), pickle_module=dill)
    cfg = payload["cfg"]

    # patch config before hydra instantiation
    cfg = _fix_modalities_in_cfg(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=None)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.model
    if getattr(cfg, "training", None) is not None and getattr(cfg.training, "use_ema", False):
        policy = workspace.ema_model

    policy.to(device)
    policy.eval()
    return policy, cfg


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="Path to diffusion_policy checkpoint .ckpt")
    ap.add_argument("--data", required=True, help="Path to .pt (obs_state, obs_image, actions, meta)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--k", type=int, default=1, help="Kept for output format compatibility (DP sampling K).")
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--out_json", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval] Device: {device}")

    # load policy
    policy, cfg = load_diffusion_policy(args.agent, device)

    # load data
    obs_state, obs_image, actions, meta = load_pt(args.data)

    # infer dims
    if isinstance(actions, torch.Tensor):
        actions_np = actions.detach().cpu().numpy()
    else:
        actions_np = np.asarray(actions)

    if isinstance(obs_state, torch.Tensor):
        obs_state_np = obs_state.detach().cpu().numpy()
    else:
        obs_state_np = np.asarray(obs_state)

    horizon = int(meta.get("horizon", actions_np.shape[1]))
    act_dim = int(meta.get("act_dim", actions_np.shape[-1]))
    n_obs_steps = int(meta.get("n_obs_steps", 1))

    # truncate N
    N = int(obs_state_np.shape[0])
    if args.max_samples is not None and args.max_samples > 0:
        N = min(N, int(args.max_samples))
    obs_state_np = obs_state_np[:N]
    actions_np = actions_np[:N]

    # images -> (N,C,H,W) uint8
    img_chw = _normalize_obs_image(obs_image)[:N]

    print(f"[eval] N={N} horizon={horizon} act_dim={act_dim} n_obs_steps={n_obs_steps}")
    print(f"[eval] obs_state: {obs_state_np.shape} dtype={obs_state_np.dtype}")
    print(f"[eval] obs_image: {img_chw.shape} dtype={img_chw.dtype}")
    print(f"[eval] actions:   {actions_np.shape} dtype={actions_np.dtype}")

    # Build obs tensors in the format used by diffusion_policy runners:
    # obs_dict['obs']   : (B, n_obs_steps, obs_dim) float32
    # obs_dict['image'] : (B, n_obs_steps, C, H, W) uint8
    #
    # We only have 1 frame per sample in the .pt, so we repeat it n_obs_steps times if needed.
    obs_dim = obs_state_np.shape[-1]
    obs_tensor = torch.from_numpy(obs_state_np.astype(np.float32)).to(device)  # (N, obs_dim)
    obs_tensor = obs_tensor[:, None, :].repeat(1, n_obs_steps, 1)              # (N, n_obs_steps, obs_dim)

    img_tensor = torch.from_numpy(img_chw).to(device)                          # (N, C, H, W) uint8
    img_tensor = img_tensor[:, None, :, :, :].repeat(1, n_obs_steps, 1, 1, 1)  # (N, n_obs_steps, C, H, W)

    # GT flat (N, H*Da)
    gt = torch.from_numpy(actions_np.astype(np.float32)).to(device)
    gt_flat = gt.reshape(N, -1)

    # Run inference + compute pred (N, H*Da)
    pred_list = []
    lat_ms = []

    # some policies implement predict_action(obs_dict) -> {'action': (B, n_action_steps, Da)}
    # We evaluate per-sample to keep memory modest and keep latency meaningful.
    for i in range(N):
        obs_dict = {
            "obs": obs_tensor[i:i+1],       # (1, n_obs_steps, obs_dim)
            "image": img_tensor[i:i+1],     # (1, n_obs_steps, C, H, W)
        }

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = policy.predict_action(obs_dict) if hasattr(policy, "predict_action") else policy(obs_dict)

        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        # extract action tensor
        if isinstance(out, dict) and "action" in out:
            act = out["action"]
        else:
            act = out

        if isinstance(act, np.ndarray):
            act = torch.from_numpy(act).to(device)
        # expected: (1, H, Da) or (1, n_action_steps, Da)
        act = act.reshape(act.shape[0], act.shape[1], -1)  # (1, T, Da')

        # ensure act_dim match (some models include extra dims)
        act = act[..., :act_dim]

        # ensure horizon length match: truncate or tile if needed
        if act.shape[1] < horizon:
            reps = int(np.ceil(horizon / act.shape[1]))
            act = act.repeat(1, reps, 1)[:, :horizon]
        else:
            act = act[:, :horizon]

        pred_list.append(act.reshape(1, -1))  # (1, H*Da)

        if (i % 200) == 0:
            print(f"[eval] processed {i}/{N}")

    pred_flat = torch.cat(pred_list, dim=0)  # (N, H*Da)

    # Metrics: match your friend's definitions
    mse_per_sample = (pred_flat - gt_flat).pow(2).mean(dim=-1)   # (N,)
    offline_action_MSE = float(mse_per_sample.mean().item())

    sm_gt = smoothness(gt_flat, horizon, act_dim)
    sm_pr = smoothness(pred_flat, horizon, act_dim)
    smooth_gt = float(sm_gt.mean().item())
    smooth_pred = float(sm_pr.mean().item())

    # Latency stats
    lat = np.asarray(lat_ms, dtype=np.float64)
    latency_stats = {
        "latency_mean_ms": float(lat.mean()) if lat.size else float("nan"),
        "latency_median_ms": float(np.median(lat)) if lat.size else float("nan"),
        "latency_min_ms": float(lat.min()) if lat.size else float("nan"),
        "latency_max_ms": float(lat.max()) if lat.size else float("nan"),
        "latency_std_ms": float(lat.std()) if lat.size else float("nan"),
        "latency_p95_ms": float(np.percentile(lat, 95)) if lat.size else float("nan"),
        "latency_p99_ms": float(np.percentile(lat, 99)) if lat.size else float("nan"),
        "frequency_hz": float(1000.0 / lat.mean()) if lat.size and lat.mean() > 0 else float("nan"),
        "num_latency_samples": int(lat.size),
    }

    # Print in friend-style
    print(f"\nK={int(args.k)}  offline_action_MSE={offline_action_MSE:.6f}  "
          f"smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}")

    # Diagnostics (helpful if scale mismatch)
    print("\n--- Diagnostics ---")
    print(f"MSE range: [{float(mse_per_sample.min().item()):.6f}, {float(mse_per_sample.max().item()):.6f}]")
    print(f"Pred action range: [{float(pred_flat.min().item()):.4f}, {float(pred_flat.max().item()):.4f}]")
    print(f"GT action range:   [{float(gt_flat.min().item()):.4f}, {float(gt_flat.max().item()):.4f}]")
    print(f"Latency mean: {latency_stats['latency_mean_ms']:.3f} ms  p95: {latency_stats['latency_p95_ms']:.3f} ms  "
          f"freq: {latency_stats['frequency_hz']:.2f} Hz")

    # Save json
    summary = {
        "checkpoint": args.agent,
        "data": args.data,
        "N": int(N),
        "horizon": int(horizon),
        "act_dim": int(act_dim),
        "n_obs_steps": int(n_obs_steps),
        "k": int(args.k),
        "offline_action_MSE": offline_action_MSE,
        "smooth_gt": smooth_gt,
        "smooth_pred": smooth_pred,
        **latency_stats,
    }

    out_path = args.out_json
    if out_path is None:
        out_dir = pathlib.Path(args.data).resolve().parent
        ckpt_name = pathlib.Path(args.agent).stem
        out_path = str(out_dir / f"offline_eval_dp_image_{ckpt_name}.json")

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"\n[eval] Wrote: {out_path}")


if __name__ == "__main__":
    main()
