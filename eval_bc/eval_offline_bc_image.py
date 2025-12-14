#!/usr/bin/env python
"""
Offline evaluation for RoboMimic BC IMAGE checkpoints using .pt data files.

Goal:
- Evaluate BC on the SAME .pt data that FGDP/InstaFlow uses (offline chunk metrics).
- Provide a FAIRER latency microbenchmark by avoiding per-iter CPU->GPU transfers and
  repeated preprocessing inside the timing loop (similar spirit to the FGDP microbench).

.pt file format (from convert_hdf5_samples.py):
    - meta: dict with obs_state_dim, goal_state_dim, act_dim, horizon, img_h, img_w
    - obs_state: (N, obs_state_dim) float
    - goal_state: (N, goal_state_dim) float
    - obs_image: (N, H, W, 3) uint8
    - goal_image: (N, H, W, 3) uint8
    - actions: (N, horizon, act_dim) float

Usage:
    python eval_offline_bc_image.py \
        --agent /path/to/bc_checkpoint.pth \
        --data /path/to/samples.pt \
        --device cuda \
        --bench_iters 500
"""

import argparse
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils


# -----------------------------
# Metrics
# -----------------------------
def smoothness(action_flat: torch.Tensor, horizon: int, act_dim: int) -> torch.Tensor:
    """
    Temporal smoothness of action chunks.
    action_flat: (B, H*act_dim) or (H*act_dim,)
    Returns: (B,) smoothness
    """
    if action_flat.ndim == 1:
        action_flat = action_flat.unsqueeze(0)
    a = action_flat.view(-1, horizon, act_dim)
    dif = a[:, 1:] - a[:, :-1]
    return dif.pow(2).sum(dim=-1).mean(dim=-1)  # (B,)


# -----------------------------
# Config helpers
# -----------------------------
def _maybe_get_list(x) -> Optional[List[str]]:
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return list(x)
    return None


# def extract_modality_keys(config, group: str, modality: str) -> List[str]:
#     """
#     Robustly extract keys from config.observation.modalities.<group>.<modality>
#     group: "obs" or "goal"
#     modality: "low_dim" or "rgb"
#     """
#     # Common robomimic config patterns vary across versions
#     paths_to_try = [
#         ("observation", "modalities", group, modality),
#         ("observation", "modalities", group, modality.upper()),
#     ]

#     for path in paths_to_try:
#         cur = config
#         ok = True
#         for p in path:
#             if hasattr(cur, p):
#                 cur = getattr(cur, p)
#             elif isinstance(cur, dict) and p in cur:
#                 cur = cur[p]
#             else:
#                 ok = False
#                 break
#         if ok:
#             lst = _maybe_get_list(cur)
#             if lst is not None:
#                 return lst

#     # Some configs store as dict: config.observation.modalities[group][modality]
#     try:
#         cur = config.observation.modalities[group][modality]
#         lst = _maybe_get_list(cur)
#         if lst is not None:
#             return lst
#     except Exception:
#         pass

#     return []


def extract_modality_keys(config, group: str, modality: str):
    """
    Safely extract modality keys from a locked robomimic config.
    Returns [] if the modality does not exist.
    """
    try:
        cur = config.observation.modalities
        cur = cur[group]
        cur = cur[modality]
        if isinstance(cur, (list, tuple)):
            return list(cur)
        return []
    except RuntimeError:
        return []
    except KeyError:
        return []


# -----------------------------
# Data loading
# -----------------------------
def load_pt_data(data_path: str):
    """
    Load .pt data file created by convert_hdf5_samples.py
    Returns tensors on CPU.
    """
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in .pt file, got {type(data)}")

    obs_state = data.get("obs_state", None)
    goal_state = data.get("goal_state", None)
    obs_image = data.get("obs_image", None)
    goal_image = data.get("goal_image", None)
    actions = data.get("actions", None)
    meta = data.get("meta", {})

    if obs_state is None:
        raise KeyError("Missing 'obs_state' in .pt")
    if obs_image is None:
        raise KeyError("Missing 'obs_image' in .pt")
    if actions is None:
        raise KeyError("Missing 'actions' in .pt")

    return obs_state, goal_state, obs_image, goal_image, actions, meta


# -----------------------------
# Low-dim slicing map (same as your low-dim script)
# -----------------------------
def build_obs_indices(obs_state_dim: int) -> Dict[str, Tuple[int, int]]:
    D = int(obs_state_dim)

    if D == 59:
        return {
            "object": (0, 14),
            "robot0_eef_pos": (14, 17),
            "robot0_eef_quat": (17, 21),
            "robot0_eef_vel_ang": (21, 24),
            "robot0_eef_vel_lin": (24, 27),
            "robot0_gripper_qpos": (27, 29),
            "robot0_gripper_qvel": (29, 31),
            "robot0_joint_pos": (31, 38),
            "robot0_joint_pos_cos": (38, 45),
            "robot0_joint_pos_sin": (45, 52),
            "robot0_joint_vel": (52, 59),
        }

    if D == 55:
        return {
            "object": (0, 10),
            "robot0_eef_pos": (10, 13),
            "robot0_eef_quat": (13, 17),
            "robot0_eef_vel_ang": (17, 20),
            "robot0_eef_vel_lin": (20, 23),
            "robot0_gripper_qpos": (23, 25),
            "robot0_gripper_qvel": (25, 27),
            "robot0_joint_pos": (27, 34),
            "robot0_joint_pos_cos": (34, 41),
            "robot0_joint_pos_sin": (41, 48),
            "robot0_joint_vel": (48, 55),
        }

    if D == 131:
        # transport two-arm layout
        obj_dim = D - 2 * 45
        if obj_dim <= 0:
            raise RuntimeError(f"Bad obj_dim={obj_dim} for obs_state_dim={D}")

        o0 = 0
        o1 = obj_dim
        r0 = o1
        r1 = r0 + 45

        obs_indices = {
            "object": (o0, o1),

            "robot0_eef_pos": (r0 + 0,  r0 + 3),
            "robot0_eef_quat": (r0 + 3,  r0 + 7),
            "robot0_eef_vel_ang": (r0 + 7,  r0 + 10),
            "robot0_eef_vel_lin": (r0 + 10, r0 + 13),
            "robot0_gripper_qpos": (r0 + 13, r0 + 15),
            "robot0_gripper_qvel": (r0 + 15, r0 + 17),
            "robot0_joint_pos": (r0 + 17, r0 + 24),
            "robot0_joint_pos_cos": (r0 + 24, r0 + 31),
            "robot0_joint_pos_sin": (r0 + 31, r0 + 38),
            "robot0_joint_vel": (r0 + 38, r0 + 45),

            "robot1_eef_pos": (r1 + 0,  r1 + 3),
            "robot1_eef_quat": (r1 + 3,  r1 + 7),
            "robot1_eef_vel_ang": (r1 + 7,  r1 + 10),
            "robot1_eef_vel_lin": (r1 + 10, r1 + 13),
            "robot1_gripper_qpos": (r1 + 13, r1 + 15),
            "robot1_gripper_qvel": (r1 + 15, r1 + 17),
            "robot1_joint_pos": (r1 + 17, r1 + 24),
            "robot1_joint_pos_cos": (r1 + 24, r1 + 31),
            "robot1_joint_pos_sin": (r1 + 31, r1 + 38),
            "robot1_joint_vel": (r1 + 38, r1 + 45),
        }
        if obs_indices["robot1_joint_vel"][1] != D:
            raise RuntimeError("Transport mapping mismatch.")
        return obs_indices

    raise RuntimeError(f"Unsupported obs_state_dim={D}. Add a mapping for this case.")


def build_lowdim_obs_dict(obs_flat: np.ndarray, low_dim_keys: List[str], obs_indices: Dict[str, Tuple[int, int]]) -> Dict[str, np.ndarray]:
    out = {}
    for k in low_dim_keys:
        s, e = obs_indices[k]
        out[k] = obs_flat[s:e].astype(np.float32)
    return out


def make_raw_obs_dict(
    obs_state_flat: np.ndarray,
    obs_img_hwc: np.ndarray,
    low_dim_keys: List[str],
    rgb_keys: List[str],
    obs_indices: Dict[str, Tuple[int, int]],
    goal_state_flat: Optional[np.ndarray] = None,
    goal_img_hwc: Optional[np.ndarray] = None,
    goal_low_dim_keys: Optional[List[str]] = None,
    goal_rgb_keys: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Build an obs dict in the typical robomimic raw format:
      - low-dim keys: (dim,) float32
      - rgb keys: (H, W, 3) uint8
    If multiple rgb keys exist but only one image is available, we replicate it.
    """
    obs = {}

    # obs low-dim
    obs.update(build_lowdim_obs_dict(obs_state_flat, low_dim_keys, obs_indices))

    # obs rgb (replicate if multiple)
    for k in rgb_keys:
        obs[k] = obs_img_hwc  # uint8 HWC

    # optional goal keys (if any in checkpoint config)
    if goal_state_flat is not None and goal_low_dim_keys:
        # if goal dims match obs dims, we can reuse obs_indices slicing
        obs.update(build_lowdim_obs_dict(goal_state_flat, goal_low_dim_keys, obs_indices))
    if goal_img_hwc is not None and goal_rgb_keys:
        for k in goal_rgb_keys:
            obs[k] = goal_img_hwc

    return obs


def make_torch_obs_dict_for_bench(
    raw_obs: Dict[str, np.ndarray],
    low_dim_keys: List[str],
    rgb_keys: List[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Convert a raw obs dict into a "preprocessed" torch dict suitable for a fairer microbench:
      - low-dim: (1, dim) float32 on device
      - rgb: (1, 3, H, W) float32 in [0,1] on device
    This avoids CPU->GPU transfer and HWC->CHW conversion inside the timing loop.
    """
    out: Dict[str, torch.Tensor] = {}

    for k in low_dim_keys:
        v = raw_obs[k]  # (dim,)
        out[k] = torch.from_numpy(v).float().unsqueeze(0).to(device)

    for k in rgb_keys:
        img = raw_obs[k]  # uint8 (H,W,3)
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
        t = torch.from_numpy(img)  # HWC uint8 on CPU
        t = t.permute(2, 0, 1).contiguous().float() / 255.0  # CHW float
        out[k] = t.unsqueeze(0).to(device)  # (1,3,H,W)

    # keep any extra keys (e.g., goal keys) in the same treatment
    for k, v in raw_obs.items():
        if k in out:
            continue
        if isinstance(v, np.ndarray):
            if v.ndim == 1:  # low-dim like
                out[k] = torch.from_numpy(v).float().unsqueeze(0).to(device)
            elif v.ndim == 3 and v.shape[-1] == 3:  # HWC image
                t = torch.from_numpy(v.astype(np.uint8)).permute(2, 0, 1).contiguous().float() / 255.0
                out[k] = t.unsqueeze(0).to(device)

    return out


# -----------------------------
# Main
# -----------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="Path to robomimic BC checkpoint .pth")
    ap.add_argument("--data", required=True, help="Path to .pt data file")
    ap.add_argument("--k", type=int, default=1, help="K parameter (for output format compatibility)")
    ap.add_argument("--device", type=str, default="cuda", help="Device to use")
    ap.add_argument("--bench_iters", type=int, default=500, help="Latency microbench iterations (chunk-level)")
    ap.add_argument("--max_samples", type=int, default=-1, help="Optionally limit samples for offline eval")
    ap.add_argument("--bench_torch_obs", action="store_true",
                    help="Use preprocessed torch obs (on-device) for microbench. Recommended for fair timing.")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval_offline_bc_image] Device: {device}")

    # Load BC policy
    print(f"[eval_offline_bc_image] Loading BC checkpoint: {args.agent}")
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent,
        device=device,
        verbose=True,
    )

    # Load config and init obs utils
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
    ObsUtils.initialize_obs_utils_with_config(config)

    # Extract keys
    obs_low_dim_keys = extract_modality_keys(config, group="obs", modality="low_dim")
    obs_rgb_keys = extract_modality_keys(config, group="obs", modality="rgb")
    goal_low_dim_keys = extract_modality_keys(config, group="goal", modality="low_dim")
    goal_rgb_keys = extract_modality_keys(config, group="goal", modality="rgb")

    print(f"[eval_offline_bc_image] obs low_dim keys: {obs_low_dim_keys}")
    print(f"[eval_offline_bc_image] obs rgb keys: {obs_rgb_keys}")
    if goal_low_dim_keys or goal_rgb_keys:
        print(f"[eval_offline_bc_image] goal low_dim keys: {goal_low_dim_keys}")
        print(f"[eval_offline_bc_image] goal rgb keys: {goal_rgb_keys}")

    # Set eval mode
    try:
        policy.policy.eval()
    except Exception:
        pass

    # Load .pt data
    print(f"[eval_offline_bc_image] Loading data: {args.data}")
    obs_state, goal_state, obs_image, goal_image, actions, meta = load_pt_data(args.data)

    obs_state_dim = int(meta.get("obs_state_dim", obs_state.shape[-1]))
    act_dim = int(meta.get("act_dim", actions.shape[-1]))
    horizon = int(meta.get("horizon", actions.shape[1] if actions.ndim == 3 else 10))

    print(f"[eval_offline_bc_image] meta: {meta}")
    print(f"[eval_offline_bc_image] obs_state: {tuple(obs_state.shape)} (dim={obs_state_dim})")
    print(f"[eval_offline_bc_image] obs_image: {tuple(obs_image.shape)}")
    print(f"[eval_offline_bc_image] actions: {tuple(actions.shape)} (act_dim={act_dim}, horizon={horizon})")

    # Indices for low-dim slicing
    obs_indices = build_obs_indices(obs_state_dim)

    # Verify required keys exist in mapping (only for low-dim keys)
    for k in obs_low_dim_keys:
        if k not in obs_indices:
            raise KeyError(f"Checkpoint expects low-dim key '{k}' not found in obs_indices mapping.")

    # Convert tensors to numpy once for raw dict construction
    obs_state_np = obs_state.numpy()
    obs_image_np = obs_image.numpy()  # uint8 HWC
    goal_state_np = goal_state.numpy() if goal_state is not None else None
    goal_image_np = goal_image.numpy() if goal_image is not None else None

    # Flatten GT actions to (N, H*act_dim)
    N = obs_state.shape[0]
    if args.max_samples > 0:
        N = min(N, args.max_samples)

    if actions.ndim == 3:
        gt_flat = actions[:N].reshape(N, -1).float()
    else:
        gt_flat = actions[:N].float()

    # Offline evaluation (chunk prediction by rolling BC H steps with fixed obs per sample)
    # Accumulate stats without storing everything
    mse_sum = 0.0
    smooth_gt_sum = 0.0
    smooth_pred_sum = 0.0

    mse_min = float("inf")
    mse_max = float("-inf")
    pred_min = float("inf")
    pred_max = float("-inf")

    print(f"[eval_offline_bc_image] Running offline inference on {N} samples...")

    for i in range(N):
        policy.start_episode()

        raw_obs = make_raw_obs_dict(
            obs_state_flat=obs_state_np[i],
            obs_img_hwc=obs_image_np[i],
            low_dim_keys=obs_low_dim_keys,
            rgb_keys=obs_rgb_keys,
            obs_indices=obs_indices,
            goal_state_flat=(goal_state_np[i] if goal_state_np is not None else None),
            goal_img_hwc=(goal_image_np[i] if goal_image_np is not None else None),
            goal_low_dim_keys=goal_low_dim_keys,
            goal_rgb_keys=goal_rgb_keys,
        )

        preds = []
        for _ in range(horizon):
            a = policy(ob=raw_obs)
            if isinstance(a, torch.Tensor):
                a = a.detach().cpu().numpy()
            a = np.asarray(a, dtype=np.float32).reshape(-1)[:act_dim]
            preds.append(a)

        pred_flat = torch.from_numpy(np.concatenate(preds, axis=0)).float()  # (H*act_dim,)

        # Metrics for this sample
        gt_i = gt_flat[i]  # (H*act_dim,)
        mse_i = (pred_flat - gt_i).pow(2).mean().item()
        sm_gt_i = smoothness(gt_i, horizon, act_dim).item()
        sm_pr_i = smoothness(pred_flat, horizon, act_dim).item()

        mse_sum += mse_i
        smooth_gt_sum += sm_gt_i
        smooth_pred_sum += sm_pr_i

        mse_min = min(mse_min, mse_i)
        mse_max = max(mse_max, mse_i)
        pred_min = min(pred_min, float(pred_flat.min().item()))
        pred_max = max(pred_max, float(pred_flat.max().item()))

        if i % 500 == 0:
            print(f"  Processed {i}/{N}")

    offline_action_MSE = mse_sum / float(N)
    smooth_gt = smooth_gt_sum / float(N)
    smooth_pred = smooth_pred_sum / float(N)

    print(f"\nK={args.k}  offline_action_MSE={offline_action_MSE:.6f}  smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}")
    print(f"\n--- Diagnostics ---")
    print(f"MSE range: [{mse_min:.6f}, {mse_max:.6f}]")
    print(f"Pred action range: [{pred_min:.4f}, {pred_max:.4f}]")
    print(f"GT action range: [{gt_flat.min().item():.4f}, {gt_flat.max().item():.4f}]")

    # --------------------
    # Latency microbench
    # One "iter" = one chunk = H sequential BC calls
    # --------------------
    print("\n[eval_offline_bc_image] Latency microbenchmark...")

    # Build a fixed raw obs once (sample 0)
    raw0 = make_raw_obs_dict(
        obs_state_flat=obs_state_np[0],
        obs_img_hwc=obs_image_np[0],
        low_dim_keys=obs_low_dim_keys,
        rgb_keys=obs_rgb_keys,
        obs_indices=obs_indices,
        goal_state_flat=(goal_state_np[0] if goal_state_np is not None else None),
        goal_img_hwc=(goal_image_np[0] if goal_image_np is not None else None),
        goal_low_dim_keys=goal_low_dim_keys,
        goal_rgb_keys=goal_rgb_keys,
    )

    # Optionally convert once to torch-on-device obs for fairer timing
    use_torch_obs = args.bench_torch_obs and (device.type == "cuda" or device.type == "cpu")
    obs0_for_bench = raw0

    if use_torch_obs:
        try:
            obs0_for_bench = make_torch_obs_dict_for_bench(raw0, obs_low_dim_keys, obs_rgb_keys, device=device)
            # quick sanity call (avoid timing failures)
            policy.start_episode()
            _ = policy(ob=obs0_for_bench)
            print("[eval_offline_bc_image] Using preprocessed torch obs (on-device) for microbench.")
        except Exception as e:
            print(f"[eval_offline_bc_image] WARNING: torch-obs microbench failed, falling back to raw obs. Error: {e}")
            obs0_for_bench = raw0
            use_torch_obs = False

    def bc_chunk_once():
        policy.start_episode()
        for _ in range(horizon):
            _ = policy(ob=obs0_for_bench)

    # Warmup
    for _ in range(50):
        bc_chunk_once()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(args.bench_iters):
        bc_chunk_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    avg_chunk_ms = (t1 - t0) * 1000.0 / float(args.bench_iters)
    avg_step_ms = avg_chunk_ms / float(horizon)

    print(
        f"\nLatency (microbench): horizon={horizon}  "
        f"avg_chunk={avg_chunk_ms:.3f} ms/iter  avg_step={avg_step_ms:.3f} ms/step"
    )
    if not use_torch_obs:
        print("[eval_offline_bc_image] NOTE: microbench used RAW obs (may include CPU->GPU transfer / preprocessing). "
              "Re-run with --bench_torch_obs for a cleaner device-only timing.")


if __name__ == "__main__":
    main()
