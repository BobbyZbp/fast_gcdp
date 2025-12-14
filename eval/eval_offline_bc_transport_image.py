#!/usr/bin/env python3
"""
TRANSPORT-ONLY: Offline eval for *image* robomimic BC checkpoints using InstaFlow-style .pt files.

.pt expected keys:
  - meta: dict with obs_state_dim, act_dim, horizon, img_h, img_w
  - obs_state: (N, 131) float32   (transport low-dim, both robots + object)
  - obs_image:
        * (N, C, H, W, 3)         multi-cam HWC
        * (N, H, W, 3*C)          packed cams
        * (N, H, W, 3)            single cam (NOT valid for transport)
    (uint8 preferred)
  - actions: (N, horizon, act_dim) float32

This script:
  - builds low_dim dict from obs_state using TRANSPORT indices
  - builds image dict for the 4 transport cameras in CHW uint8
  - evaluates MSE vs GT action chunk
  - prints chunk latency microbench (avg_chunk_ms, avg_step_ms)
"""

import argparse
import time
import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils


# -----------------------
# Metrics
# -----------------------
def smoothness(action_flat: torch.Tensor, horizon: int, act_dim: int) -> torch.Tensor:
    a = action_flat.view(-1, horizon, act_dim)
    dif = a[:, 1:] - a[:, :-1]
    return dif.pow(2).sum(dim=-1).mean(dim=-1)  # (B,)


# -----------------------
# Robomimic helpers
# -----------------------
def get_keys_from_config(config, group: str) -> list:
    """group in {"low_dim", "image"}"""
    try:
        return list(getattr(config.observation.modalities.obs, group))
    except Exception:
        pass
    try:
        return list(config.observation.modalities.obs[group])
    except Exception:
        return []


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
        raise KeyError("Missing 'obs_image' in .pt (this script is for image checkpoints)")
    if actions is None:
        raise KeyError("Missing 'actions' in .pt")

    return obs_state, obs_image, actions, meta


def _to_uint8(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype != np.uint8:
        mx = float(np.max(x)) if x.size else 0.0
        if mx <= 1.5:
            x = np.clip(x, 0.0, 1.0) * 255.0
        x = np.clip(x, 0.0, 255.0).astype(np.uint8)
    return x


def ensure_uint8_chw(img: np.ndarray) -> np.ndarray:
    """
    Return CHW uint8 contiguous image (3,H,W) from common formats.
    Robomimic image encoders / randomizers expect channel-first.
    """
    img = _to_uint8(img)
    img = np.asarray(img)

    # HWC -> CHW
    if img.ndim == 3 and img.shape[-1] == 3:
        img = np.transpose(img, (2, 0, 1))

    # Already CHW
    if img.ndim == 3 and img.shape[0] == 3:
        return np.ascontiguousarray(img)

    raise RuntimeError(f"ensure_uint8_chw: expected (H,W,3) or (3,H,W), got {img.shape}")


def build_transport_image_obs(img: np.ndarray, image_keys: list) -> dict:
    """
    TRANSPORT expects 4 cams in this order (from checkpoint):
      ['shouldercamera0_image', 'robot0_eye_in_hand_image',
       'shouldercamera1_image', 'robot1_eye_in_hand_image']

    Supports obs_image sample formats:
      - (C, H, W, 3)      where C == 4
      - (H, W, 3*C)       where C == 4
      - (H, W, 3)         NOT allowed for transport
    Returns dict: key -> (3,H,W) uint8
    """
    img = np.asarray(img)
    out = {}

    if len(image_keys) != 4:
        raise RuntimeError(f"Transport-only: checkpoint must expect 4 image keys, got {len(image_keys)}: {image_keys}")

    # Case A: (C,H,W,3)
    if img.ndim == 4 and img.shape[-1] == 3:
        C = img.shape[0]
        if C != 4:
            raise RuntimeError(f"Transport-only: expected obs_image sample (4,H,W,3), got (C,H,W,3) with C={C}")
        for i, k in enumerate(image_keys):
            out[k] = ensure_uint8_chw(img[i])
        return out

    # Case B: (H,W,3*C)
    if img.ndim == 3 and img.shape[-1] % 3 == 0:
        H, W, CC = img.shape
        cams = CC // 3
        if cams != 4:
            raise RuntimeError(f"Transport-only: expected packed 4 cams (H,W,12), got (H,W,{CC}) => cams={cams}")
        for i, k in enumerate(image_keys):
            out[k] = ensure_uint8_chw(img[..., 3 * i : 3 * (i + 1)])
        return out

    # Case C: (H,W,3) single cam -> not valid
    if img.ndim == 3 and img.shape[-1] == 3:
        raise RuntimeError("Transport-only: pt provides single cam (H,W,3) but transport BC expects 4 cams.")

    raise RuntimeError(f"Unrecognized transport obs_image sample shape: {img.shape}")


def build_lowdim_obs(obs_flat: np.ndarray, lowdim_keys: list, obs_indices: dict) -> dict:
    out = {}
    for k in lowdim_keys:
        s, e = obs_indices[k]
        out[k] = obs_flat[s:e].astype(np.float32)
    return out


# -----------------------
# Main
# -----------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="Path to robomimic BC checkpoint .pth")
    ap.add_argument("--data", required=True, help="Path to .pt data file (must include obs_image)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--k", type=int, default=1, help="(kept for output format compatibility)")
    ap.add_argument("--max_samples", type=int, default=-1, help="limit N for quick tests (-1 = all)")
    ap.add_argument("--bench_iters", type=int, default=500, help="latency microbench iterations")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval_bc_transport_image_pt] Device: {device}")

    # Load policy + config
    print(f"[eval_bc_transport_image_pt] Loading BC checkpoint: {args.agent}")
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent,
        device=device,
        verbose=True,
    )
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
    ObsUtils.initialize_obs_utils_with_config(config)

    lowdim_keys = get_keys_from_config(config, "low_dim")
    image_keys = get_keys_from_config(config, "image")
    print(f"[eval_bc_transport_image_pt] low_dim keys ({len(lowdim_keys)}): {lowdim_keys}")
    print(f"[eval_bc_transport_image_pt] image keys  ({len(image_keys)}): {image_keys}")

    # Transport expected image keys (order matters)
    expected_image_keys = [
        "shouldercamera0_image",
        "robot0_eye_in_hand_image",
        "shouldercamera1_image",
        "robot1_eye_in_hand_image",
    ]
    if image_keys != expected_image_keys:
        print("[warn] checkpoint image keys differ from expected transport order.")
        print(f"  got: {image_keys}")
        print(f"  exp: {expected_image_keys}")
        # Still proceed, but your PT image order must match *image_keys*.

    try:
        policy.policy.eval()
    except Exception:
        pass

    # Load .pt
    print(f"[eval_bc_transport_image_pt] Loading data: {args.data}")
    obs_state, obs_image, actions, meta = load_pt(args.data)

    obs_state_dim = int(meta.get("obs_state_dim", obs_state.shape[-1]))
    if obs_state_dim != 131:
        raise RuntimeError(f"Transport-only: expected obs_state_dim=131, got {obs_state_dim}. Wrong .pt? meta={meta}")

    print(f"[eval_bc_transport_image_pt] meta: {meta}")
    print(f"[eval_bc_transport_image_pt] obs_state shape: {tuple(obs_state.shape)} dtype={obs_state.dtype}")
    print(f"[eval_bc_transport_image_pt] obs_image shape: {tuple(obs_image.shape)} dtype={obs_image.dtype}")
    print(f"[eval_bc_transport_image_pt] actions shape:   {tuple(actions.shape)} dtype={actions.dtype}")

    horizon = int(meta.get("horizon", actions.shape[1]))
    act_dim = int(meta.get("act_dim", actions.shape[-1]))

    # N
    N = int(obs_state.shape[0])
    if args.max_samples is not None and args.max_samples > 0:
        N = min(N, int(args.max_samples))
    obs_state = obs_state[:N]
    obs_image = obs_image[:N]
    actions = actions[:N]

    # Flatten GT
    gt_tensor = actions.reshape(N, -1).float()  # (N, horizon*act_dim)

    # -----------------------------
    # TRANSPORT low-dim mapping (obs_state_dim=131)
    # See your printed sorted state keys.
    # object=14, and each robot has:
    # eef_pos(3), eef_quat(4), eef_vel_ang(3), eef_vel_lin(3),
    # gripper_qpos(2), gripper_qvel(2),
    # joint_pos/cos/sin/vel (7 each)
    # -----------------------------
    obs_indices = {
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

        "robot1_eef_pos": (59, 62),
        "robot1_eef_quat": (62, 66),
        "robot1_eef_vel_ang": (66, 69),
        "robot1_eef_vel_lin": (69, 72),
        "robot1_gripper_qpos": (72, 74),
        "robot1_gripper_qvel": (74, 76),
        "robot1_joint_pos": (76, 83),
        "robot1_joint_pos_cos": (83, 90),
        "robot1_joint_pos_sin": (90, 97),
        "robot1_joint_vel": (97, 104),
    }

    missing = [k for k in lowdim_keys if k not in obs_indices]
    if missing:
        raise KeyError(
            f"Transport-only: checkpoint requires low_dim keys {missing} not in mapping.\n"
            f"lowdim_keys={lowdim_keys}\n"
            f"Known keys={sorted(list(obs_indices.keys()))}"
        )

    # Convert to numpy
    obs_np = obs_state.numpy()
    img_np = obs_image.numpy()

    # Quick sanity on first sample
    print("[eval_bc_transport_image_pt] Sanity check first sample:")
    for k in lowdim_keys:
        s, e = obs_indices[k]
        print(f"  lowdim[{k}]: slice=({s},{e}) shape={(e-s,)}")
    print(f"  img sample shape: {img_np[0].shape} dtype={img_np[0].dtype}")

    # --------------------
    # Main offline eval
    # --------------------
    all_predictions = []
    print(f"[eval_bc_transport_image_pt] Running inference on {N} samples...")

    for i in range(N):
        policy.start_episode()

        obs_dict = {}
        obs_dict.update(build_lowdim_obs(obs_np[i], lowdim_keys, obs_indices))
        obs_dict.update(build_transport_image_obs(img_np[i], image_keys))

        preds_for_sample = []
        for _ in range(horizon):
            pred = policy(ob=obs_dict)
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            pred = np.asarray(pred, dtype=np.float32).reshape(-1)
            preds_for_sample.append(pred[:act_dim])

        all_predictions.append(np.concatenate(preds_for_sample, axis=0))

        if i % 500 == 0:
            print(f"  Processed {i}/{N} samples")

    pred_tensor = torch.tensor(np.array(all_predictions), dtype=torch.float32)
    print(f"[eval_bc_transport_image_pt] Predictions shape: {tuple(pred_tensor.shape)}")
    print(f"[eval_bc_transport_image_pt] Ground truth shape: {tuple(gt_tensor.shape)}")

    mse = (pred_tensor - gt_tensor).pow(2).mean(dim=-1)
    sm_gt = smoothness(gt_tensor, horizon, act_dim)
    sm_pred = smoothness(pred_tensor, horizon, act_dim)

    offline_action_MSE = mse.mean().item()
    smooth_gt = sm_gt.mean().item()
    smooth_pred = sm_pred.mean().item()

    print(
        f"\nK={args.k}  offline_action_MSE={offline_action_MSE:.6f}  "
        f"smooth(gt)={smooth_gt:.6f}  smooth(pred)={smooth_pred:.6f}"
    )

    print(f"\n--- Diagnostics ---")
    print(f"MSE range: [{mse.min().item():.6f}, {mse.max().item():.6f}]")
    print(f"Pred action range: [{pred_tensor.min().item():.4f}, {pred_tensor.max().item():.4f}]")
    print(f"GT action range: [{gt_tensor.min().item():.4f}, {gt_tensor.max().item():.4f}]")

    # --------------------
    # Latency microbench
    # One "iter" = one chunk (horizon repeated BC calls) on a fixed sample.
    # --------------------
    def bc_chunk_fixed():
        policy.start_episode()
        obs_dict = {}
        obs_dict.update(build_lowdim_obs(obs_np[0], lowdim_keys, obs_indices))
        obs_dict.update(build_transport_image_obs(img_np[0], image_keys))
        for _ in range(horizon):
            _ = policy(ob=obs_dict)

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

    avg_chunk_ms = (t1 - t0) * 1000.0 / args.bench_iters
    avg_step_ms = avg_chunk_ms / float(horizon)
    print(
        f"\nLatency (microbench): horizon={horizon}  avg_chunk={avg_chunk_ms:.3f} ms/iter  "
        f"avg_step={avg_step_ms:.3f} ms/step"
    )


if __name__ == "__main__":
    main()
