import argparse
import os
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data/rlbench_episodes")
    ap.add_argument("--task", type=str, required=True,
                    help="RLBench task name, e.g., ReachTarget, PickAndLift, OpenDrawer")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--img_size", type=int, default=64)
    ap.add_argument("--camera", type=str, default="front",
                    help="camera name in RLBench: front/left_shoulder/right_shoulder/wrist/overhead")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # RLBench imports (you must have rlbench + pyrep installed)
    from rlbench.environment import Environment
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.observation_config import ObservationConfig, CameraConfig
    from rlbench.tasks import (ReachTarget, PickAndLift, OpenDrawer, CloseDrawer,
                               PushButton, SlideBlockToTarget, StackBlocks)

    np.random.seed(args.seed)

    # Map string -> RLBench Task class
    task_map = {
        "ReachTarget": ReachTarget,
        "PickAndLift": PickAndLift,
        "OpenDrawer": OpenDrawer,
        "CloseDrawer": CloseDrawer,
        "PushButton": PushButton,
        "SlideBlockToTarget": SlideBlockToTarget,
        "StackBlocks": StackBlocks,
    }
    assert args.task in task_map, f"Unknown task {args.task}. Supported: {list(task_map.keys())}"

    cam_cfg = CameraConfig(rgb=True, depth=False, mask=False, point_cloud=False, image_size=(args.img_size, args.img_size))
    obs_cfg = ObservationConfig()
    obs_cfg.set_all(False)
    # Low-dim state
    obs_cfg.joint_positions = True
    obs_cfg.joint_velocities = True
    obs_cfg.gripper_open = True
    obs_cfg.gripper_pose = True
    obs_cfg.task_low_dim_state = True  # includes task-specific info (often goal-ish), if available
    # One camera
    setattr(obs_cfg, f"{args.camera}_camera", cam_cfg)

    action_mode = MoveArmThenGripper(
        arm_action_mode=EndEffectorPoseViaPlanning(),
        gripper_action_mode=Discrete()
    )

    env = Environment(action_mode, obs_cfg, headless=True)
    env.launch()

    task = env.get_task(task_map[args.task])

    for ep in range(args.episodes):
        # reset task
        descriptions, obs = task.reset()

        obs_states = []
        actions = []
        images = []

        for t in range(args.max_steps):
            # sample random action (placeholder) OR use demonstration API if you have it
            # NOTE: for real demos, you should record expert demonstrations, not random.
            # RLBench provides task.get_demos(...) but it depends on dataset availability.
            action = np.zeros(task.action_shape, dtype=np.float32)

            # simple random exploration for now (not good for learning), but gets pipeline working
            # You should replace this with demos if you have RLBench dataset.
            action[:3] = np.random.uniform(-0.01, 0.01, size=3)   # delta position
            action[3:7] = np.array([1, 0, 0, 0], dtype=np.float32) # quaternion (identity)
            action[7:] = np.random.randint(0, 2, size=action.shape[0]-7) if action.shape[0] > 7 else action[7:]

            obs, reward, terminate = task.step(action)

            # Build low-dim obs_state vector
            # You can change this later; keep it simple & consistent.
            state = np.concatenate([
                obs.joint_positions,
                obs.joint_velocities,
                np.array([obs.gripper_open], dtype=np.float32),
                obs.gripper_pose,
                obs.task_low_dim_state if obs.task_low_dim_state is not None else np.zeros(0, dtype=np.float32),
            ], axis=0).astype(np.float32)

            # Image
            cam = getattr(obs, f"{args.camera}_rgb")
            # cam comes as (H,W,3) uint8 in RLBench
            img = cam.astype(np.uint8)

            obs_states.append(state)
            actions.append(action.astype(np.float32))
            images.append(img)

            if terminate:
                break

        # save episode
        obs_state = np.stack(obs_states, 0)
        actions_arr = np.stack(actions, 0)
        obs_image = np.stack(images, 0)

        out_path = os.path.join(args.out_dir, f"{args.task}_ep{ep:04d}.npz")
        np.savez_compressed(out_path, obs_state=obs_state, actions=actions_arr, obs_image=obs_image)
        print(f"Saved {out_path}  T={obs_state.shape[0]}  Ds={obs_state.shape[1]}  Da={actions_arr.shape[1]}")

    env.shutdown()

if __name__ == "__main__":
    main()
