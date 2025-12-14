#!/usr/bin/env python
import argparse
import time
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils


def build_obs_indices(D):
    if D == 55:
        return {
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

    if D == 59:
        return {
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

    if D == 131:  # transport
        obj = D - 90
        r0 = obj
        r1 = r0 + 45
        return {
            'object': (0, obj),
            'robot0_eef_pos': (r0, r0+3),
            'robot0_eef_quat': (r0+3, r0+7),
            'robot0_eef_vel_ang': (r0+7, r0+10),
            'robot0_eef_vel_lin': (r0+10, r0+13),
            'robot0_gripper_qpos': (r0+13, r0+15),
            'robot0_gripper_qvel': (r0+15, r0+17),
            'robot0_joint_pos': (r0+17, r0+24),
            'robot0_joint_pos_cos': (r0+24, r0+31),
            'robot0_joint_pos_sin': (r0+31, r0+38),
            'robot0_joint_vel': (r0+38, r0+45),
            'robot1_eef_pos': (r1, r1+3),
            'robot1_eef_quat': (r1+3, r1+7),
            'robot1_eef_vel_ang': (r1+7, r1+10),
            'robot1_eef_vel_lin': (r1+10, r1+13),
            'robot1_gripper_qpos': (r1+13, r1+15),
            'robot1_gripper_qvel': (r1+15, r1+17),
            'robot1_joint_pos': (r1+17, r1+24),
            'robot1_joint_pos_cos': (r1+24, r1+31),
            'robot1_joint_pos_sin': (r1+31, r1+38),
            'robot1_joint_vel': (r1+38, r1+45),
        }

    raise RuntimeError(f"Unsupported obs dim {D}")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bench_iters", type=int, default=500)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # load BC
    policy, ckpt = FileUtils.policy_from_checkpoint(
        ckpt_path=args.agent, device=device, verbose=False
    )
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt)
    ObsUtils.initialize_obs_utils_with_config(config)

    obs_keys = list(config.observation.modalities.obs.low_dim)

    # load data
    data = torch.load(args.data, map_location="cpu")
    obs = data["obs_state"][0]
    H = data["meta"]["horizon"]

    obs_indices = build_obs_indices(obs.shape[-1])

    obs_dict = {
        k: obs[s:e].to(device)
        for k, (s, e) in obs_indices.items()
        if k in obs_keys
    }

    def bc_chunk():
        policy.start_episode()
        for _ in range(H):
            _ = policy(ob=obs_dict)

    # warmup
    for _ in range(50):
        bc_chunk()
    if device.type == "cuda":
        torch.cuda.synchronize()

    # benchmark
    t0 = time.time()
    for _ in range(args.bench_iters):
        bc_chunk()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()

    ms = (t1 - t0) * 1000 / args.bench_iters
    print(f"BC low-dim | chunk={ms:.3f} ms | step={ms/H:.3f} ms")


if __name__ == "__main__":
    main()
