import argparse
import time
import torch
import numpy as np

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--data", required=True)  # .pt low-dim samples
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bench_iters", type=int, default=500)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -----------------------
    # Load BC policy
    # -----------------------
    policy, ckpt = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent,
        device=device,
        verbose=False,
    )
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt)
    ObsUtils.initialize_obs_utils_with_config(config)

    policy.policy.eval()

    # -----------------------
    # Load low-dim data
    # -----------------------
    data = torch.load(args.data, map_location="cpu")
    obs_state = data["obs_state"]          # (N, obs_dim)
    horizon = data["meta"]["horizon"]      # should be 10

    obs_np = obs_state.numpy()

    # -----------------------
    # Build one fixed obs dict
    # -----------------------
    obs_keys = list(config.observation.modalities.obs.low_dim)

    # Hard mapping already verified in your pipeline
    obs_indices = data["meta"]["obs_indices"]

    def build_obs(obs_flat):
        return {
            k: torch.tensor(obs_flat[s:e], device=device)
            for k, (s, e) in obs_indices.items()
            if k in obs_keys
        }

    fixed_obs = build_obs(obs_np[0])

    # -----------------------
    # One chunk = H BC steps
    # -----------------------
    def bc_chunk():
        policy.start_episode()
        for _ in range(horizon):
            _ = policy(ob=fixed_obs)

    # -----------------------
    # Warmup
    # -----------------------
    for _ in range(50):
        bc_chunk()
    if device.type == "cuda":
        torch.cuda.synchronize()

    # -----------------------
    # Benchmark
    # -----------------------
    t0 = time.time()
    for _ in range(args.bench_iters):
        bc_chunk()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    avg_chunk_ms = (t1 - t0) * 1000.0 / args.bench_iters
    avg_step_ms = avg_chunk_ms / horizon

    print(
        f"BC LOW-DIM | batch=1 | horizon={horizon} | "
        f"chunk={avg_chunk_ms:.3f} ms | step={avg_step_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
