#!/usr/bin/env python
"""
Offline MSE evaluation for Diffusion Policy checkpoints.

Measures:
- offline_action_MSE: MSE between predicted and ground truth action chunks
- smoothness: temporal smoothness of action sequences  
- latency: policy inference timing

Properly handles rotation_6d conversion to match DP's training format.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import dill
import hydra

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.model.common.rotation_transformer import RotationTransformer


def smoothness_chunk(action_flat: np.ndarray, H: int, Da: int) -> float:
    """
    Compute temporal smoothness of action chunk.
    Lower = smoother (less change between consecutive actions).
    """
    a = action_flat.reshape(-1, H, Da)
    dif = a[:, 1:, :] - a[:, :-1, :]
    per_ex = np.mean(np.sum(dif * dif, axis=-1), axis=-1)
    return float(np.mean(per_ex))


def debug_print(msg):
    print(msg)
    sys.stdout.flush()


def convert_actions_to_rotation_6d(actions: np.ndarray, rotation_transformer: RotationTransformer) -> np.ndarray:
    """
    Convert 7-dim actions (pos=3, axis_angle=3, gripper=1) to 
    10-dim actions (pos=3, rotation_6d=6, gripper=1).
    
    This matches what DP does during training in _data_to_obs().
    """
    pos = actions[..., :3]
    rot = actions[..., 3:6]  # axis-angle
    gripper = actions[..., 6:]
    
    # Convert axis-angle to rotation_6d
    rot_6d = rotation_transformer.forward(rot)
    
    return np.concatenate([pos, rot_6d, gripper], axis=-1).astype(np.float32)


def load_diffusion_policy(checkpoint_path, device):
    """Load diffusion policy from checkpoint."""
    payload = torch.load(open(checkpoint_path, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    
    # Create workspace and load weights
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=None)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    # Get policy (use EMA if available)
    if cfg.training.use_ema:
        policy = workspace.ema_model
    else:
        policy = workspace.model
    
    policy.to(device)
    policy.eval()
    
    return policy, cfg


def eval_offline_dp(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    debug_print(f"[eval_offline_dp] Device: {device}")

    # Load policy
    debug_print(f"[eval_offline_dp] Loading checkpoint: {args.agent}")
    policy, cfg = load_diffusion_policy(args.agent, device)
    model_name = Path(args.agent).stem

    # Get config info
    task_cfg = cfg.task
    obs_keys = list(task_cfg.obs_keys)
    obs_dim = task_cfg.obs_dim
    action_dim = task_cfg.action_dim
    n_obs_steps = task_cfg.env_runner.n_obs_steps
    n_action_steps = task_cfg.env_runner.n_action_steps
    horizon = task_cfg.dataset.horizon
    abs_action = task_cfg.get('abs_action', True)
    rotation_rep = task_cfg.dataset.get('rotation_rep', 'rotation_6d')
    
    debug_print(f"[eval_offline_dp] obs_keys: {obs_keys}")
    debug_print(f"[eval_offline_dp] obs_dim: {obs_dim}, action_dim: {action_dim}")
    debug_print(f"[eval_offline_dp] n_obs_steps: {n_obs_steps}, n_action_steps: {n_action_steps}")
    debug_print(f"[eval_offline_dp] horizon: {horizon}")
    debug_print(f"[eval_offline_dp] abs_action: {abs_action}, rotation_rep: {rotation_rep}")

    # Create rotation transformer (same as used in training)
    rotation_transformer = RotationTransformer(from_rep='axis_angle', to_rep=rotation_rep)

    # Use horizon from args or config
    H = args.horizon if args.horizon else n_action_steps
    debug_print(f"[eval_offline_dp] Using horizon H={H} for evaluation")

    # Load dataset
    dataset_path = Path(args.dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    debug_print(f"[eval_offline_dp] Loading dataset: {dataset_path}")

    stride = args.stride

    # Accumulators
    mse_sum = 0.0
    sm_gt_sum = 0.0
    sm_pred_sum = 0.0
    n_windows = 0
    latencies_ms = []

    with h5py.File(dataset_path, "r") as f:
        data_grp = f["data"]
        demo_names = sorted(data_grp.keys())

        if args.max_episodes and args.max_episodes > 0:
            demo_names = demo_names[:args.max_episodes]

        debug_print(f"[eval_offline_dp] Evaluating {len(demo_names)} episodes, H={H}, stride={stride}")

        # Debug: print action stats
        first_demo = data_grp[demo_names[0]]
        debug_print(f"\n[DEBUG] Raw dataset action shape: {first_demo['actions'].shape}")
        debug_print(f"[DEBUG] Raw action[0]: {first_demo['actions'][0]}")
        
        # Show converted action
        test_action = first_demo['actions'][:1].astype(np.float32)
        test_action_6d = convert_actions_to_rotation_6d(test_action, rotation_transformer)
        debug_print(f"[DEBUG] Converted action[0] (rotation_6d): {test_action_6d[0]}")
        debug_print(f"[DEBUG] Converted action dim: {test_action_6d.shape[-1]}\n")

        # Count total windows for progress
        total_windows = 0
        for demo_name in demo_names:
            T = data_grp[demo_name]["actions"].shape[0]
            n_win = max(0, (T - n_obs_steps - H + 1) // stride + 1)
            total_windows += n_win
        debug_print(f"[eval_offline_dp] Total windows to evaluate: {total_windows}\n")

        for ep_idx, demo_name in enumerate(demo_names):
            demo = data_grp[demo_name]
            raw_actions = demo["actions"][()].astype(np.float32)
            T = raw_actions.shape[0]
            
            # Convert actions to rotation_6d format (same as DP training)
            if abs_action:
                actions = convert_actions_to_rotation_6d(raw_actions, rotation_transformer)
            else:
                actions = raw_actions
            
            Da = actions.shape[1]

            # Preload observations
            demo_obs = {}
            for key in obs_keys:
                if key not in demo["obs"]:
                    raise KeyError(f"Missing obs key: {key}")
                demo_obs[key] = demo["obs"][key][()].astype(np.float32)

            # Number of windows (need n_obs_steps for context)
            ep_n_win = (T - n_obs_steps - H + 1) // stride + 1
            if ep_n_win <= 0:
                continue

            # Print episode start
            debug_print(f"  {demo_name} ({ep_idx+1}/{len(demo_names)}): T={T}, windows={ep_n_win}")

            for win_idx in range(ep_n_win):
                t0 = win_idx * stride + n_obs_steps - 1  # Start after obs context

                # Build observation input (n_obs_steps of history)
                # Shape: (n_obs_steps, obs_dim)
                obs_seq = []
                for t in range(t0 - n_obs_steps + 1, t0 + 1):
                    obs_t = []
                    for key in obs_keys:
                        obs_t.append(demo_obs[key][t].reshape(-1))
                    obs_seq.append(np.concatenate(obs_t))
                obs_seq = np.stack(obs_seq, axis=0)  # (n_obs_steps, obs_dim)
                
                # Add batch dimension: (1, n_obs_steps, obs_dim)
                obs_batch = obs_seq[np.newaxis, :, :]
                
                # Convert to torch
                obs_dict = {
                    'obs': torch.from_numpy(obs_batch).float().to(device)
                }

                # Ground truth chunk (already converted to rotation_6d)
                gt_chunk = actions[t0:t0+H]  # (H, Da)
                if gt_chunk.shape[0] < H:
                    continue  # Skip incomplete windows

                # Run policy with timing
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_start = time.perf_counter()

                with torch.no_grad():
                    action_dict = policy.predict_action(obs_dict)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lat_ms = (time.perf_counter() - t_start) * 1000.0
                latencies_ms.append(lat_ms)

                # Get predicted actions
                pred_actions = action_dict['action'].cpu().numpy()  # (1, pred_horizon, action_dim)
                pred_chunk = pred_actions[0, :H, :]  # (H, Da) - take first H steps

                # Debug first window
                if n_windows == 0:
                    debug_print(f"\n[DEBUG] First prediction:")
                    debug_print(f"  GT shape: {gt_chunk.shape}, Pred shape: {pred_chunk.shape}")
                    debug_print(f"  GT[0]: {gt_chunk[0]}")
                    debug_print(f"  Pred[0]: {pred_chunk[0]}")
                    debug_print(f"  Diff[0]: {pred_chunk[0] - gt_chunk[0]}")
                    debug_print(f"  MSE this window: {np.mean((pred_chunk - gt_chunk)**2):.6f}\n")

                gt_flat = gt_chunk.reshape(1, -1)
                pred_flat = pred_chunk.reshape(1, -1)

                mse = float(np.mean((pred_flat - gt_flat) ** 2))
                sm_gt = smoothness_chunk(gt_flat, H, Da)
                sm_pred = smoothness_chunk(pred_flat, H, Da)

                mse_sum += mse
                sm_gt_sum += sm_gt
                sm_pred_sum += sm_pred
                n_windows += 1

                # Progress: print every 50 windows
                if n_windows % 50 == 0:
                    running_mse = mse_sum / n_windows
                    avg_lat = np.mean(latencies_ms)
                    print(f"    Progress: {n_windows}/{total_windows} windows | "
                          f"MSE: {running_mse:.6f} | Latency: {avg_lat:.1f}ms", end='\r')
                    sys.stdout.flush()

            # Print newline after episode completes
            print()  # Clear the progress line

    if n_windows == 0:
        raise RuntimeError("No windows evaluated")

    offline_action_MSE = mse_sum / n_windows
    smooth_gt = sm_gt_sum / n_windows
    smooth_pred = sm_pred_sum / n_windows

    lat = np.array(latencies_ms)
    latency_stats = {
        "latency_mean_ms": float(np.mean(lat)),
        "latency_median_ms": float(np.median(lat)),
        "latency_std_ms": float(np.std(lat)),
        "latency_min_ms": float(np.min(lat)),
        "latency_max_ms": float(np.max(lat)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_p99_ms": float(np.percentile(lat, 99)),
        "frequency_hz": float(1000.0 / np.mean(lat)),
    }

    debug_print(f"\nK={args.k}  offline_action_MSE={offline_action_MSE:.6f}  "
          f"smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}")

    debug_print(f"\nLatency: {latency_stats['latency_mean_ms']:.2f} ms "
          f"({latency_stats['frequency_hz']:.1f} Hz)")

    summary = {
        "model_name": model_name,
        "agent_path": str(args.agent),
        "dataset_path": str(args.dataset_path),
        "horizon": H,
        "stride": stride,
        "k": args.k,
        "num_windows": n_windows,
        "num_episodes": len(demo_names),
        "offline_action_MSE": offline_action_MSE,
        "smooth_gt": smooth_gt,
        "smooth_pred": smooth_pred,
        "obs_keys": obs_keys,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "n_obs_steps": n_obs_steps,
        "n_action_steps": n_action_steps,
        "rotation_rep": rotation_rep,
        **latency_stats,
    }

    out_path = Path(args.out_json) if args.out_json else \
               Path(args.dataset_path).parent / f"offline_eval_dp_{model_name}.json"

    with open(out_path, "w") as f_out:
        json.dump(summary, f_out, indent=2)
    debug_print(f"\nSaved to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help="Path to DP checkpoint .ckpt")
    parser.add_argument("--dataset_path", required=True, help="Path to HDF5 dataset")
    parser.add_argument("--horizon", type=int, default=None, help="Action horizon (default: n_action_steps from config)")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride")
    parser.add_argument("--max_episodes", type=int, default=None, help="Max episodes to eval")
    parser.add_argument("--k", type=int, default=1, help="K parameter (for output format)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--out_json", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    eval_offline_dp(args)


if __name__ == "__main__":
    main()