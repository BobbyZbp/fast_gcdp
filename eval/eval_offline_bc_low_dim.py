#!/usr/bin/env python
"""
Offline evaluation for robomimic BC checkpoints using .pt data files.

This evaluates BC on the SAME .pt data that InstaFlow uses, ensuring
fair comparison with identical ground truth data.

.pt file format (from convert_hdf5_samples.py):
    - meta: dict with obs_state_dim, goal_state_dim, act_dim, horizon, img_h, img_w
    - obs_state: (N, obs_state_dim) float
    - goal_state: (N, goal_state_dim) float  
    - obs_image: (N, H, W, 3) uint8
    - goal_image: (N, H, W, 3) uint8
    - actions: (N, horizon, act_dim) float

Usage:
    python eval_bc_on_pt.py \
        --agent /path/to/bc_checkpoint.pth \
        --data /path/to/samples.pt \
        --k 1
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils


def smoothness(action_flat: torch.Tensor, horizon: int, act_dim: int) -> torch.Tensor:
    """
    Compute temporal smoothness of action chunk.
    Same implementation as InstaFlow eval.
    """
    a = action_flat.view(-1, horizon, act_dim)
    dif = a[:, 1:] - a[:, :-1]
    return dif.pow(2).sum(dim=-1).mean(dim=-1)  # (B,)


def get_obs_keys_from_config(config) -> list:
    """Extract low_dim obs keys from checkpoint config."""
    try:
        return list(config.observation.modalities.obs.low_dim)
    except Exception:
        pass
    try:
        return list(config.observation.modalities.obs["low_dim"])
    except Exception:
        pass
    raise RuntimeError("Could not extract low_dim obs keys from checkpoint config")


def load_pt_data(data_path: str):
    """
    Load .pt data file in the format created by convert_hdf5_samples.py
    
    Returns:
        obs_state: (N, obs_state_dim) tensor
        actions: (N, horizon, act_dim) tensor  
        meta: dict with dimensions
    """
    data = torch.load(data_path, map_location='cpu', weights_only=False)
    
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in .pt file, got {type(data)}")
    
    print(f"[load_pt_data] Keys in .pt file: {list(data.keys())}")
    
    # Get the data in the format from convert_hdf5_samples.py
    obs_state = data.get('obs_state')
    actions = data.get('actions')
    meta = data.get('meta', {})
    
    if obs_state is None:
        raise KeyError("Could not find 'obs_state' in .pt file")
    if actions is None:
        raise KeyError("Could not find 'actions' in .pt file")
    
    # Also get goal_state if available (for potential future use)
    goal_state = data.get('goal_state', None)
    
    return obs_state, actions, meta, goal_state


def build_obs_dict_from_flat(obs_flat: np.ndarray, obs_keys: list, obs_indices: dict) -> dict:
    """
    Convert flat observation vector back to dict format expected by robomimic policy.
    
    Args:
        obs_flat: (obs_dim,) flat observation (55 dims from .pt file)
        obs_keys: list of observation keys the BC model expects
        obs_indices: dict mapping key -> (start_idx, end_idx) in the flat obs
    
    Returns:
        obs_dict: dict mapping key -> np.array
    """
    obs_dict = {}
    for key in obs_keys:
        start, end = obs_indices[key]
        obs_dict[key] = obs_flat[start:end].astype(np.float32)
    return obs_dict


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help="Path to robomimic BC checkpoint .pth")
    parser.add_argument("--data", required=True, help="Path to .pt data file")
    parser.add_argument("--k", type=int, default=1, help="K parameter (for output format compatibility)")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--bench_iters", type=int, default=500, help="latency microbench iterations (chunk-level)")

    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval_bc_on_pt] Device: {device}")
    
    # Load BC policy
    print(f"[eval_bc_on_pt] Loading BC checkpoint: {args.agent}")
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent,
        device=device,
        verbose=True,
    )
    
    # Get config and initialize obs utils
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
    ObsUtils.initialize_obs_utils_with_config(config)
    
    # Get obs keys from checkpoint config
    obs_keys = get_obs_keys_from_config(config)
    print(f"[eval_bc_on_pt] BC model obs keys: {obs_keys}")
    
    # Set to eval mode
    try:
        policy.policy.eval()
    except Exception:
        pass
    
    # Load .pt data
    print(f"[eval_bc_on_pt] Loading data: {args.data}")
    obs_state, actions, meta, goal_state = load_pt_data(args.data)
    
    print(f"[eval_bc_on_pt] meta: {meta}")
    print(f"[eval_bc_on_pt] obs_state shape: {obs_state.shape}")
    print(f"[eval_bc_on_pt] actions shape: {actions.shape}")
    
    # Extract dimensions from meta
    obs_state_dim = meta.get('obs_state_dim', obs_state.shape[-1])
    act_dim = meta.get('act_dim', actions.shape[-1])
    horizon = meta.get('horizon', actions.shape[1] if actions.ndim == 3 else 10)
    
    print(f"[eval_bc_on_pt] obs_state_dim={obs_state_dim}, act_dim={act_dim}, horizon={horizon}")
    
    N = obs_state.shape[0]
    print(f"[eval_bc_on_pt] num_samples={N}")
    
    # Flatten actions to (N, horizon * act_dim) for MSE computation
    if actions.ndim == 3:
        # (N, horizon, act_dim) -> (N, horizon * act_dim)
        actions_flat = actions.reshape(N, -1)
    else:
        actions_flat = actions
    
    gt_tensor = actions_flat.float()
    
    # Mapping from .pt file obs_state (55 dims) to BC model's expected keys
    # Based on HDF5 sorted key order:
    #   object: [0:10], robot0_eef_pos: [10:13], robot0_eef_quat: [13:17],
    #   robot0_eef_vel_ang: [17:20], robot0_eef_vel_lin: [20:23],
    #   robot0_gripper_qpos: [23:25], robot0_gripper_qvel: [25:27],
    #   robot0_joint_pos: [27:34], robot0_joint_pos_cos: [34:41],
    #   robot0_joint_pos_sin: [41:48], robot0_joint_vel: [48:55]
    
    # -----------------------------
    # obs_indices switch-case
    # -----------------------------
    D = int(obs_state_dim)

    if D == 59:
        # object is 14D here (total 59)
        obs_indices = {
            'object': (0, 14),
            'robot0_eef_pos': (14, 17),
            'robot0_eef_quat': (17, 21),
            'robot0_eef_vel_ang': (21, 24),
            'robot0_eef_vel_lin': (24, 27),
            'robot0_gripper_qpos': (27, 29),
            'robot0_gripper_qvel': (29, 31),
            'robot0_joint_pos': (31, 38),
            'robot0_joint_pos_cos': (38, 45),
            'robot0_joint_pos_sin': (45, 52),
            'robot0_joint_vel': (52, 59),
        }

    elif D == 55:
        # older layout where object is 10D (total 55)
        obs_indices = {
            'object': (0, 10),
            'robot0_eef_pos': (10, 13),
            'robot0_eef_quat': (13, 17),
            'robot0_eef_vel_ang': (17, 20),
            'robot0_eef_vel_lin': (20, 23),
            'robot0_gripper_qpos': (23, 25),
            'robot0_gripper_qvel': (25, 27),
            'robot0_joint_pos': (27, 34),
            'robot0_joint_pos_cos': (34, 41),
            'robot0_joint_pos_sin': (41, 48),
            'robot0_joint_vel': (48, 55),
        }

    elif D == 131:
        # transport (two-arm) low-dim layout from sorted obs keys:
        # object (obj_dim) + robot0 block (45) + robot1 block (45) = 131
        # robot block dims assume:
        #   eef_pos(3), eef_quat(4), eef_vel_ang(3), eef_vel_lin(3),
        #   gripper_qpos(2), gripper_qvel(2),
        #   joint_pos(7), joint_pos_cos(7), joint_pos_sin(7), joint_vel(7)
        obj_dim = D - 2 * 45  # should be 41 for transport_samples.pt
        if obj_dim <= 0:
            raise RuntimeError(f"Bad obj_dim={obj_dim} for obs_state_dim={D}")

        # Offsets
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

        # sanity: last index should land exactly on D
        if obs_indices["robot1_joint_vel"][1] != D:
            raise RuntimeError(
                f"Transport mapping mismatch: ends at {obs_indices['robot1_joint_vel'][1]} but D={D}"
            )
        

    else:
        raise RuntimeError(
            f"Unsupported obs_state_dim={D}. Add a mapping for this case."
        )
    
    # Verify all BC model keys are available
    for key in obs_keys:
        if key not in obs_indices:
            raise KeyError(f"BC model requires '{key}' but it's not in obs_indices mapping")
    
    print(f"[eval_bc_on_pt] BC model obs_keys: {obs_keys}")
    print(f"[eval_bc_on_pt] Extracting indices: {[(k, obs_indices[k]) for k in obs_keys]}")
    
    # Convert to numpy
    obs_np = obs_state.numpy()
    
    # Process samples
    all_predictions = []
    latencies_ms = []
    
    print(f"[eval_bc_on_pt] Running inference on {N} samples...")
    
    for i in range(N):
        # Reset RNN state for each sample
        policy.start_episode()
        
        # Build obs dict from flat state
        obs_flat = obs_np[i]
        obs_dict = build_obs_dict_from_flat(obs_flat, obs_keys, obs_indices)
        
        # Time the inference
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        
        # Run policy for horizon steps
        preds_for_sample = []
        for h in range(horizon):
            pred = policy(ob=obs_dict)
            
            # Convert to numpy
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            pred = np.asarray(pred, dtype=np.float32).reshape(-1)
            
            # Take only act_dim dimensions (in case policy outputs more)
            preds_for_sample.append(pred[:act_dim])
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
        
        # Stack predictions: (horizon, act_dim) -> (horizon * act_dim,)
        full_pred = np.concatenate(preds_for_sample, axis=0)
        all_predictions.append(full_pred)
        
        if i % 500 == 0:
            print(f"  Processed {i}/{N} samples")
    
    # Convert predictions to tensor
    pred_tensor = torch.tensor(np.array(all_predictions), dtype=torch.float32)
    
    print(f"[eval_bc_on_pt] Predictions shape: {pred_tensor.shape}")
    print(f"[eval_bc_on_pt] Ground truth shape: {gt_tensor.shape}")
    
    # Compute metrics (same as InstaFlow eval)
    mse = (pred_tensor - gt_tensor).pow(2).mean(dim=-1)  # (N,)
    sm_gt = smoothness(gt_tensor, horizon, act_dim)  # (N,)
    sm_pred = smoothness(pred_tensor, horizon, act_dim)  # (N,)
    
    # Aggregate
    offline_action_MSE = mse.mean().item()
    smooth_gt = sm_gt.mean().item()
    smooth_pred = sm_pred.mean().item()
    
    # Print results in same format as InstaFlow
    print(f"\nK={args.k}  offline_action_MSE={offline_action_MSE:.6f}  smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}")
    
    # Latency stats
    lat = np.array(latencies_ms)
    print(f"\nLatency: {np.mean(lat):.2f} ms ({1000.0/np.mean(lat):.1f} Hz)")
    
    # Diagnostics
    print(f"\n--- Diagnostics ---")
    print(f"MSE range: [{mse.min().item():.6f}, {mse.max().item():.6f}]")
    print(f"Pred action range: [{pred_tensor.min().item():.4f}, {pred_tensor.max().item():.4f}]")
    print(f"GT action range: [{gt_tensor.min().item():.4f}, {gt_tensor.max().item():.4f}]")

        # --------------------
    # Latency microbench (FGDP-style)
    # One "iter" = one chunk (horizon repeated BC calls) on a fixed sample.
    # --------------------
    # Build a fixed obs_dict once to avoid timing Python dict construction / slicing.
    fixed_obs_dict = build_obs_dict_from_flat(obs_np[0], obs_keys, obs_indices)

    def bc_chunk_fixed():
        # keep episode semantics consistent with your eval loop (RNN reset per chunk)
        policy.start_episode()
        for _ in range(horizon):
            _ = policy(ob=fixed_obs_dict)

    # Warmup
    for _ in range(50):
        bc_chunk_fixed()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(args.bench_iters):
        bc_chunk_fixed()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    avg_chunk_ms = (t1 - t0) * 1000.0 / float(args.bench_iters)
    avg_step_ms = avg_chunk_ms / float(horizon)

    print(
        f"\nLatency (microbench): horizon={horizon}  "
        f"avg_chunk={avg_chunk_ms:.3f} ms/iter  avg_step={avg_step_ms:.3f} ms/step"
    )



if __name__ == "__main__":
    main()