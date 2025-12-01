"""
=============================================================================
eval_dp.py

A general-purpose evaluator for Diffusion Policy models trained using the
robomimic training framework. This script loads a config (JSON) and a saved 
checkpoint (.pth), reconstructs the environment and policy, and performs 
rollouts to compute success rate and other statistics.

This evaluator is task-agnostic: it works for Lift, Can, Square, Transport,
or any other robomimic-compatible dataset, as long as the config and 
checkpoint match in shape.

Usage Example:

    python eval_dp.py \
        --config path/to/config.json \
        --ckpt   path/to/model_epoch_150.pth \
        --n_episodes 50 \
        --horizon 400 \
        --device cuda

Arguments:
    --config:  JSON config file used for training or a template config file.
    --ckpt:    Model checkpoint path (.pth).
    --n_episodes: Number of evaluation episodes.
    --horizon: Rollout horizon. Transport may require horizon ~700.
    --device: 'cpu' or 'cuda'. If omitted, uses config.train.cuda.
    --render: Whether to render onscreen (slow).

This file is designed to mirror robomimic's training pipeline, so it uses:
    - ObsUtils to parse observation specifications
    - EnvUtils to reconstruct environments from metadata
    - algo_factory to build the policy network
    - RolloutPolicy to wrap the model for stepping
=============================================================================
"""

import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import torch

import robomimic
import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.utils.file_utils import maybe_dict_from_checkpoint
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy


def make_env_and_meta(config):
    """
    Build robosuite environments and extract dataset metadata.

    This follows the same logic as robomimic's training pipeline:
    - Read dataset path from config.train.data
    - Load environment metadata (env_name, initial states, randomization)
    - Load observation and action shape metadata
    - Create robosuite environment from metadata
    
    Returns:
        envs: OrderedDict{env_name: environment instance}
        env_meta: metadata dict for the environment
        shape_meta: observation/action dimensions
    """

    # Normalize config.train.data to a list
    if isinstance(config.train.data, str):
        with config.values_unlocked():
            config.train.data = [{"path": config.train.data}]

    dataset_cfg = config.train.data[0]
    dataset_path = os.path.expanduser(dataset_cfg["path"])
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    print(f"[eval_dp] Using dataset: {dataset_path}")

    # Load environment metadata (states, env_name, etc.)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path)

    # Allow config overrides to modify metadata (rarely used)
    from robomimic.utils.python_utils import deep_update
    deep_update(env_meta, config.experiment.env_meta_update_dict)

    # Shape metadata defines obs/action dimensions
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_config=dataset_cfg,
        action_keys=config.train.action_keys,
        all_obs_keys=config.all_obs_keys,
        verbose=True,
    )

    # Create environment
    env_kwargs = dict(
        env_meta=env_meta,
        env_name=env_meta["env_name"],
        render=False,
        render_offscreen=False,
        use_image_obs=shape_meta["use_images"],
    )
    env = EnvUtils.create_env_from_metadata(**env_kwargs)
    env = EnvUtils.wrap_env_from_config(env, config=config)

    envs = OrderedDict()
    env_key = os.path.splitext(os.path.basename(dataset_path))[0]
    envs[env_key] = env

    return envs, env_meta, shape_meta


def main(args):
    # -------------------------------------------------------------------------
    # Load config (same behavior as train.py)
    # -------------------------------------------------------------------------
    ext_cfg = json.load(open(args.config, "r"))
    config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)
    config.lock()

    # -------------------------------------------------------------------------
    # Device selection
    # -------------------------------------------------------------------------
    if args.device is not None:
        try_cuda = (args.device == "cuda")
    else:
        try_cuda = config.train.cuda
    device = TorchUtils.get_torch_device(try_to_use_cuda=try_cuda)
    print(f"[eval_dp] Using device: {device}")

    # -------------------------------------------------------------------------
    # Initialize observation parser
    # -------------------------------------------------------------------------
    ObsUtils.initialize_obs_utils_with_config(config)

    # -------------------------------------------------------------------------
    # Recreate environment and metadata
    # -------------------------------------------------------------------------
    envs, env_meta, shape_meta = make_env_and_meta(config)

    # -------------------------------------------------------------------------
    # Build model
    # -------------------------------------------------------------------------
    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta["all_shapes"],
        ac_dim=shape_meta["ac_dim"],
        device=device,
    )
    print("\n[eval_dp] Model:\n", model)

    # -------------------------------------------------------------------------
    # Load checkpoint
    # -------------------------------------------------------------------------
    ckpt_path = args.ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"\n[eval_dp] Loading checkpoint from {ckpt_path}")
    ckpt_dict = maybe_dict_from_checkpoint(ckpt_path)

    model.deserialize(ckpt_dict["model"])

    obs_norm_stats = ckpt_dict.get("obs_normalization_stats", None)
    act_norm_stats = ckpt_dict.get("action_normalization_stats", None)

    # Wrap model for rollouts
    policy = RolloutPolicy(
        model,
        obs_normalization_stats=obs_norm_stats,
        action_normalization_stats=act_norm_stats,
    )

    # Rollout horizon
    horizon = args.horizon if args.horizon is not None else 400
    print(f"[eval_dp] Rollout horizon: {horizon}")
    print(f"[eval_dp] Num episodes: {args.n_episodes}")

    # -------------------------------------------------------------------------
    # Rollout and compute results
    # -------------------------------------------------------------------------
    all_rollout_logs, _ = TrainUtils.rollout_with_stats(
        policy=policy,
        envs=envs,
        horizon=horizon,
        use_goals=config.use_goals,
        num_episodes=args.n_episodes,
        render=args.render,
        video_dir=None,
        epoch=0,
        video_skip=5,
        terminate_on_success=False,
    )

    # -------------------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------------------
    print("\n================ Evaluation Results ================\n")
    for env_name, logs in all_rollout_logs.items():
        print(f"Env: {env_name}")
        for k, v in logs.items():
            print(f"  {k}: {v}")
        success = logs.get("success_rate", None)
        if success is not None:
            print(f"\n  >>> Success Rate: {success * 100:.2f}%\n")
    print("===================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, required=True,
                        help="Path to diffusion_policy_*.json or saved config.json.")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint .pth file.")
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--render", action="store_true")

    args = parser.parse_args()
    main(args)
