#!/usr/bin/env python3
"""
Offline MSE evaluation for Diffusion Policy IMAGE checkpoints on .pt files.

Measures:
- offline_action_MSE: MSE between predicted and ground truth action chunks
- smoothness: temporal smoothness of action sequences  
- latency: policy inference timing

Usage:
    python eval_offline_dp_image.py \
        --agent /path/to/epoch=0300-test_mean_score=1.000.ckpt \
        --data /path/to/lift_image.pt \
        --device cuda:0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import dill
import hydra
from omegaconf import OmegaConf


# =============================================================================
# Utilities
# =============================================================================

def debug_print(msg):
    print(msg)
    sys.stdout.flush()


def smoothness_chunk(action_flat: np.ndarray, H: int, Da: int) -> float:
    """Temporal smoothness - lower = smoother."""
    a = action_flat.reshape(-1, H, Da)
    dif = a[:, 1:, :] - a[:, :-1, :]
    per_ex = np.mean(np.sum(dif * dif, axis=-1), axis=-1)
    return float(np.mean(per_ex))


def axis_angle_to_rot6d(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle (*, 3) to rotation 6d (*, 6) using Rodrigues formula."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    theta = np.maximum(theta, 1e-8)
    k = aa / theta
    
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zeros = np.zeros_like(kx)
    
    # Skew-symmetric matrix K
    K = np.stack([
        np.stack([zeros, -kz, ky], axis=-1),
        np.stack([kz, zeros, -kx], axis=-1),
        np.stack([-ky, kx, zeros], axis=-1),
    ], axis=-2)  # (..., 3, 3)
    
    I = np.eye(3, dtype=np.float32)
    sin_t = np.sin(theta)[..., None]
    cos_t = np.cos(theta)[..., None]
    
    # Rodrigues: R = I + sin(θ)K + (1-cos(θ))K²
    R = I + sin_t * K + (1.0 - cos_t) * (K @ K)
    
    # 6D representation: first two columns of R
    rot6d = np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)
    return rot6d.astype(np.float32)


def convert_action_7_to_10(action_7: np.ndarray) -> np.ndarray:
    """Convert 7-dim (pos + axis_angle + gripper) to 10-dim (pos + rot6d + gripper)."""
    pos = action_7[..., :3]
    aa = action_7[..., 3:6]
    grip = action_7[..., 6:7]
    rot6d = axis_angle_to_rot6d(aa)
    return np.concatenate([pos, rot6d, grip], axis=-1).astype(np.float32)


# =============================================================================
# Model Loading
# =============================================================================

def load_diffusion_policy(checkpoint_path: str, device: torch.device):
    """Load DP checkpoint via workspace."""
    debug_print(f"[load] Loading: {checkpoint_path}")
    
    payload = torch.load(open(checkpoint_path, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    
    if not OmegaConf.is_config(cfg):
        cfg = OmegaConf.create(cfg)
    
    # Instantiate workspace
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=None)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    # Get policy (use EMA if available)
    if hasattr(cfg, 'training') and cfg.training.use_ema:
        policy = workspace.ema_model
        which = 'ema_model'
    else:
        policy = workspace.model
        which = 'model'
    
    policy.to(device)
    policy.eval()
    debug_print(f"[load] Using: {which}")
    
    return policy, cfg


# =============================================================================
# Data Loading
# =============================================================================

def load_pt_data(path: str) -> dict:
    """Load .pt data file and print info."""
    data = torch.load(path, map_location='cpu', weights_only=False)
    
    debug_print(f"\n[data] Loaded: {path}")
    debug_print(f"[data] Keys: {list(data.keys())}")
    
    if 'meta' in data:
        debug_print(f"[data] meta: {data['meta']}")
    
    for key in ['obs_state', 'obs_image', 'actions']:
        if key in data:
            arr = data[key]
            if isinstance(arr, torch.Tensor):
                debug_print(f"[data] {key}: {arr.shape} {arr.dtype}")
            elif isinstance(arr, np.ndarray):
                debug_print(f"[data] {key}: {arr.shape} {arr.dtype}")
    
    return data


# =============================================================================
# Main Evaluation
# =============================================================================

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help="DP checkpoint .ckpt")
    parser.add_argument("--data", required=True, help=".pt data file")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--k", type=int, default=1, help="K param for output")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    debug_print(f"[eval] Device: {device}")
    
    # -------------------------------------------------------------------------
    # Load policy
    # -------------------------------------------------------------------------
    policy, cfg = load_diffusion_policy(args.agent, device)
    model_name = Path(args.agent).stem
    
    # Extract config
    policy_cfg = cfg.policy
    shape_meta = policy_cfg.shape_meta
    n_obs_steps = policy_cfg.n_obs_steps
    n_action_steps = policy_cfg.n_action_steps
    horizon = policy_cfg.horizon
    action_dim = shape_meta.action.shape[0]  # Should be 10
    
    # Get observation keys by type
    rgb_keys = []
    low_dim_keys = []
    for key, attr in shape_meta.obs.items():
        obs_type = attr.get('type', 'low_dim')
        if obs_type == 'rgb':
            rgb_keys.append(key)
        else:
            low_dim_keys.append(key)
    
    debug_print(f"\n[config] Policy: {policy_cfg._target_}")
    debug_print(f"[config] n_obs_steps={n_obs_steps}, n_action_steps={n_action_steps}, horizon={horizon}")
    debug_print(f"[config] action_dim={action_dim}")
    debug_print(f"[config] rgb_keys: {rgb_keys}")
    debug_print(f"[config] low_dim_keys: {low_dim_keys}")
    
    # Print expected shapes
    debug_print("\n[config] Expected obs shapes:")
    for key, attr in shape_meta.obs.items():
        debug_print(f"  {key}: {list(attr.shape)} (type={attr.get('type', 'low_dim')})")
    
    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    data = load_pt_data(args.data)
    meta = data['meta']
    
    # Get arrays
    obs_state = data['obs_state']
    if isinstance(obs_state, torch.Tensor):
        obs_state = obs_state.numpy()
    obs_state = obs_state.astype(np.float32)
    
    obs_image = data['obs_image']
    if isinstance(obs_image, torch.Tensor):
        obs_image = obs_image.numpy()
    # obs_image: (N, num_cams, H, W, C) uint8
    
    actions = data['actions']
    if isinstance(actions, torch.Tensor):
        actions = actions.numpy()
    actions = actions.astype(np.float32)
    # actions: (N, horizon, 7) - pos + axis_angle + gripper
    
    pt_image_keys = meta.get('image_keys', rgb_keys)
    pt_act_dim = meta['act_dim']  # 7
    pt_horizon = meta['horizon']  # 10
    
    debug_print(f"\n[data] pt_image_keys: {pt_image_keys}")
    debug_print(f"[data] pt_act_dim={pt_act_dim}, pt_horizon={pt_horizon}")
    debug_print(f"[data] obs_state shape: {obs_state.shape}")
    debug_print(f"[data] obs_image shape: {obs_image.shape}")
    debug_print(f"[data] actions shape: {actions.shape}")
    
    # -------------------------------------------------------------------------
    # State indices (from sorted HDF5 keys)
    # -------------------------------------------------------------------------
    # These indices map into the 55-dim obs_state vector
    obs_indices = {
        'robot0_eef_pos': (10, 13),      # 3-dim
        'robot0_eef_quat': (13, 17),     # 4-dim
        'robot0_gripper_qpos': (23, 25), # 2-dim
    }
    
    # Verify we have all needed low_dim keys
    for key in low_dim_keys:
        if key not in obs_indices:
            debug_print(f"[WARN] Missing obs_indices for low_dim key: {key}")
    
    # -------------------------------------------------------------------------
    # Evaluation loop
    # -------------------------------------------------------------------------
    N = obs_state.shape[0]
    if args.max_samples and args.max_samples > 0:
        N = min(N, args.max_samples)
    
    # Use minimum of data horizon and policy n_action_steps
    H = min(pt_horizon, n_action_steps)
    
    debug_print(f"\n[eval] Evaluating {N} samples, H={H}")
    
    mse_sum = 0.0
    sm_gt_sum = 0.0
    sm_pred_sum = 0.0
    latencies_ms = []
    n_eval = 0
    
    for i in range(N):
        # ---------------------------------------------------------------------
        # Build observation dict
        # Format: {key: (1, n_obs_steps, *shape)}
        # ---------------------------------------------------------------------
        obs_dict = {}
        
        # Low-dim state observations
        for key in low_dim_keys:
            if key in obs_indices:
                start_idx, end_idx = obs_indices[key]
                val = obs_state[i, start_idx:end_idx]  # (dim,)
                # Tile for n_obs_steps: (1, n_obs_steps, dim)
                val = np.tile(val[None, None, :], (1, n_obs_steps, 1))
                obs_dict[key] = torch.from_numpy(val).float().to(device)
        
        # Image observations
        # obs_image[i] is (num_cams, H, W, C) uint8
        for cam_idx, key in enumerate(pt_image_keys):
            if key in rgb_keys:
                img_hwc = obs_image[i, cam_idx]  # (84, 84, 3) uint8
                # Convert to CHW and normalize to [0, 1]
                img_chw = np.transpose(img_hwc, (2, 0, 1)).astype(np.float32) / 255.0
                # Tile for n_obs_steps: (1, n_obs_steps, C, H, W)
                val = np.tile(img_chw[None, None, :, :, :], (1, n_obs_steps, 1, 1, 1))
                obs_dict[key] = torch.from_numpy(val).float().to(device)
        
        # Debug first sample
        if i == 0:
            debug_print("\n[debug] First sample obs_dict shapes:")
            for key, val in obs_dict.items():
                debug_print(f"  {key}: {val.shape} {val.dtype}")
        
        # ---------------------------------------------------------------------
        # Ground truth actions - convert 7-dim to 10-dim
        # ---------------------------------------------------------------------
        gt_7 = actions[i, :H, :]  # (H, 7)
        gt_10 = convert_action_7_to_10(gt_7)  # (H, 10)
        
        if i == 0:
            debug_print(f"\n[debug] GT action conversion:")
            debug_print(f"  gt_7[0]: {gt_7[0]}")
            debug_print(f"  gt_10[0]: {gt_10[0]}")
        
        # ---------------------------------------------------------------------
        # Run inference
        # ---------------------------------------------------------------------
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        out = policy.predict_action(obs_dict)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        
        # Get predicted actions: (1, n_action_steps, action_dim) -> (H, action_dim)
        pred = out['action'].cpu().numpy()[0, :H, :]
        
        if i == 0:
            debug_print(f"\n[debug] Prediction:")
            debug_print(f"  pred shape: {pred.shape}")
            debug_print(f"  pred[0]: {pred[0]}")
            debug_print(f"  diff[0]: {pred[0] - gt_10[0]}")
        
        # ---------------------------------------------------------------------
        # Compute metrics
        # ---------------------------------------------------------------------
        gt_flat = gt_10.reshape(1, -1)
        pred_flat = pred.reshape(1, -1)
        
        mse = float(np.mean((pred_flat - gt_flat) ** 2))
        sm_gt = smoothness_chunk(gt_flat, H, action_dim)
        sm_pred = smoothness_chunk(pred_flat, H, action_dim)
        
        mse_sum += mse
        sm_gt_sum += sm_gt
        sm_pred_sum += sm_pred
        n_eval += 1
        
        # Progress
        if (i + 1) % 100 == 0 or i == 0:
            running_mse = mse_sum / n_eval
            avg_lat = np.mean(latencies_ms)
            debug_print(f"  [{i+1}/{N}] MSE={running_mse:.6f} Latency={avg_lat:.1f}ms")
    
    # -------------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------------
    offline_mse = mse_sum / n_eval
    smooth_gt = sm_gt_sum / n_eval
    smooth_pred = sm_pred_sum / n_eval
    
    lat = np.array(latencies_ms)
    
    debug_print(f"\n{'='*60}")
    debug_print(f"K={args.k}  offline_action_MSE={offline_mse:.6f}  "
                f"smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}")
    debug_print(f"\nLatency: {np.mean(lat):.2f} ms ({1000/np.mean(lat):.1f} Hz)")
    debug_print(f"Latency p95: {np.percentile(lat, 95):.2f} ms")
    debug_print(f"{'='*60}")
    
    # Save results
    summary = {
        "model_name": model_name,
        "agent_path": str(args.agent),
        "data_path": str(args.data),
        "k": args.k,
        "num_samples": n_eval,
        "horizon": H,
        "offline_action_MSE": offline_mse,
        "smooth_gt": smooth_gt,
        "smooth_pred": smooth_pred,
        "n_obs_steps": n_obs_steps,
        "n_action_steps": n_action_steps,
        "action_dim": action_dim,
        "rgb_keys": rgb_keys,
        "low_dim_keys": low_dim_keys,
        "latency_mean_ms": float(np.mean(lat)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "frequency_hz": float(1000 / np.mean(lat)),
    }
    
    out_path = Path(args.out_json) if args.out_json else \
               Path(args.data).parent / f"offline_eval_{model_name}.json"
    
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    debug_print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()