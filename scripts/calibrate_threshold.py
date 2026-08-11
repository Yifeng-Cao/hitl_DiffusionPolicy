#!/usr/bin/env python
"""
Calibrate a HITL uncertainty threshold by rolling out the policy on a set of
validation-like seeds and taking a quantile of the per-step uncertainty values.

This implements the threshold calibration step described in the paper:
"Uncertainty Comes for Free: Human-in-the-Loop Policies with Diffusion Models".

Usage:
    python scripts/calibrate_threshold.py \\
        --checkpoint data/outputs/.../checkpoints/epoch=0150-test_mean_score=1.000.ckpt \\
        --n_episodes 50 \\
        --quantile 0.95 \\
        --output_json data/uncertainty_viz/threshold.json

The script produces a JSON file of the form:

    {
        "checkpoint": "...",
        "n_episodes": 50,
        "n_uncertainty_samples": 2134,
        "quantile": 0.95,
        "threshold": 0.00213,
        "per_episode_success": [...],
        "per_episode_mean_uncertainty": [...],
        "all_uncertainties": [...]
    }

which can be consumed by rollout_with_uncertainty.py or downstream analysis.

Note: this rollouts the policy on the train env (the robomimic Lift) using
seeds from `--start_seed` onward. The paper uses "held-out validation trajectories"
— for an imitation-learning setting, rolling out the policy on seeds not used
in the dataset is a reasonable proxy.
"""

import sys
import os
import pathlib
import argparse
import json
import collections
import numpy as np
import torch
import hydra

ROOT_DIR = str(pathlib.Path(__file__).parent.parent)
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import robomimic.utils.file_utils as FileUtils

from diffusion_policy.workspace.train_diffusion_transformer_hybrid_workspace import \
    TrainDiffusionTransformerHybridWorkspace
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env_runner.robomimic_image_runner import create_env
from diffusion_policy.uncertainty import UncertaintyEstimator


def load_policy(ckpt_path, device):
    """Load policy + normalizer + cfg from a checkpoint."""
    payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = payload['cfg']
    workspace = TrainDiffusionTransformerHybridWorkspace(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.model
    if cfg.training.use_ema and workspace.ema_model is not None:
        policy = workspace.ema_model
    policy.eval().to(device)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    normalizer = dataset.get_normalizer()
    return policy, normalizer, cfg


def build_env(cfg, render_obs_key='agentview_image'):
    """Build a single (non-vectorized) robomimic Lift env."""
    dataset_path = os.path.expanduser(cfg.task.dataset_path)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    env_meta['env_kwargs']['use_object_obs'] = False
    abs_action = cfg.task.get('abs_action', False)
    if abs_action:
        env_meta['env_kwargs']['controller_configs']['control_delta'] = False
    robomimic_env = create_env(env_meta=env_meta, shape_meta=cfg.task.shape_meta)
    robomimic_env.env.hard_reset = False
    env = RobomimicImageWrapper(
        env=robomimic_env,
        shape_meta=cfg.task.shape_meta,
        init_state=None,
        render_obs_key=render_obs_key,
    )
    return env, abs_action


def undo_rotation_transform_action(action, rotation_transformer):
    raw_shape = action.shape
    if raw_shape[-1] == 20:
        action = action.reshape(*raw_shape[:-1], 2, 10)
    d_rot = action.shape[-1] - 4
    pos = action[..., :3]
    rot = action[..., 3:3 + d_rot]
    gripper = action[..., 3 + d_rot:]
    rot = rotation_transformer.inverse(rot)
    out = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)
    if raw_shape[-1] == 20:
        out = out.reshape(*raw_shape[:-1], 14)
    return out


def run_one_episode(env, policy, estimator, cfg, seed, max_steps, abs_action,
                    rotation_transformer, device):
    """Run one episode and return list of per-chunk uncertainty + success flag."""
    n_obs_steps = cfg.n_obs_steps
    n_action_steps = cfg.n_action_steps

    env.seed(seed)
    obs = env.reset()
    policy.reset()

    obs_deque = collections.deque(maxlen=n_obs_steps)
    for _ in range(n_obs_steps):
        obs_deque.append(obs)

    per_chunk_uncertainty = []
    step = 0
    success = False
    done = False
    last_action = None

    while not done and step < max_steps:
        single_obs = {k: obs_deque[-1][k] for k in obs_deque[-1]}
        try:
            unc = estimator.estimate(
                obs_dict=single_obs,
                obs_history=list(obs_deque),
                last_action=last_action,
            )
            if not np.isnan(unc):
                per_chunk_uncertainty.append(float(unc))
        except Exception as e:
            print(f"    [warn] uncertainty error at step {step}: {e}")

        obs_dict_b = {}
        for k in single_obs:
            stack = np.stack([obs_deque[i][k] for i in range(n_obs_steps)], axis=0)
            obs_dict_b[k] = torch.from_numpy(stack).float().to(device).unsqueeze(0)

        with torch.no_grad():
            action_dict = policy.predict_action(obs_dict_b)
        action_np = action_dict['action'].detach().cpu().numpy()[0]
        if abs_action:
            action_np = undo_rotation_transform_action(action_np, rotation_transformer)

        for k in range(min(n_action_steps, action_np.shape[0])):
            if step >= max_steps:
                break
            obs, reward, done, info = env.step(action_np[k])
            obs_deque.append(obs)
            last_action = action_np[k].copy()
            if reward > 0.5:
                success = True
            step += 1
            if done or success:
                break
        if success:
            break

    return per_chunk_uncertainty, success, step


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate HITL uncertainty threshold via policy rollouts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained policy checkpoint.')
    parser.add_argument('--output_json', type=str,
                        default='data/uncertainty_viz/threshold.json',
                        help='Where to write the threshold JSON.')
    parser.add_argument('--n_episodes', type=int, default=50,
                        help='Number of rollouts to aggregate uncertainty over.')
    parser.add_argument('--start_seed', type=int, default=200000,
                        help='First seed; each episode uses start_seed + i.')
    parser.add_argument('--max_steps', type=int, default=400,
                        help='Cap on env steps per episode.')
    parser.add_argument('--quantile', type=float, default=0.95,
                        help='Quantile of uncertainty samples to use as threshold.')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Vector field sample count (paper: 100).')
    parser.add_argument('--radius', type=float, default=0.05,
                        help='Vector field sampling radius in meters (paper: 0.05).')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Weight on intra-mode variance term.')
    args = parser.parse_args()

    if not (0 < args.quantile < 1):
        parser.error(f"--quantile must be in (0, 1), got {args.quantile}")

    device = torch.device(args.device)

    print(f"[1/4] loading policy: {args.checkpoint}")
    policy, normalizer, cfg = load_policy(args.checkpoint, device)

    print("[2/4] building env")
    env, abs_action = build_env(cfg)
    rotation_transformer = None
    if abs_action:
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

    print("[3/4] creating uncertainty estimator")
    estimator = UncertaintyEstimator(
        policy=policy,
        normalizer=normalizer['action'],
        n_samples=args.n_samples,
        radius=args.radius,
        alpha=args.alpha,
        device=device,
    )

    print(f"[4/4] rolling out {args.n_episodes} episodes (seeds {args.start_seed}-{args.start_seed + args.n_episodes - 1})")
    all_uncertainties = []
    per_ep_means = []
    per_ep_success = []
    for i in range(args.n_episodes):
        seed = args.start_seed + i
        uncs, success, steps = run_one_episode(
            env=env, policy=policy, estimator=estimator, cfg=cfg,
            seed=seed, max_steps=args.max_steps, abs_action=abs_action,
            rotation_transformer=rotation_transformer, device=device,
        )
        all_uncertainties.extend(uncs)
        per_ep_means.append(float(np.mean(uncs)) if uncs else float('nan'))
        per_ep_success.append(bool(success))
        print(f"  ep {i+1:3d}/{args.n_episodes} seed={seed} steps={steps:3d} "
              f"success={success} n_unc={len(uncs):3d} "
              f"mean_unc={per_ep_means[-1]:.5f}")

    if not all_uncertainties:
        print("error: no uncertainty samples collected, aborting")
        sys.exit(1)

    all_unc_array = np.array(all_uncertainties)
    threshold = float(np.quantile(all_unc_array, args.quantile))
    success_rate = float(np.mean(per_ep_success))

    print()
    print('=' * 70)
    print("Calibration Summary")
    print('=' * 70)
    print(f"  checkpoint:            {args.checkpoint}")
    print(f"  n_episodes:            {args.n_episodes}")
    print(f"  success_rate:          {success_rate:.3f}")
    print(f"  n_uncertainty_samples: {len(all_unc_array)}")
    print(f"  uncertainty min:       {all_unc_array.min():.6f}")
    print(f"  uncertainty median:    {np.median(all_unc_array):.6f}")
    print(f"  uncertainty mean:      {all_unc_array.mean():.6f}")
    print(f"  uncertainty max:       {all_unc_array.max():.6f}")
    print(f"  threshold (q={args.quantile}): {threshold:.6f}")
    print()

    out_path = pathlib.Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'checkpoint': args.checkpoint,
            'n_episodes': args.n_episodes,
            'start_seed': args.start_seed,
            'max_steps': args.max_steps,
            'quantile': args.quantile,
            'threshold': threshold,
            'success_rate': success_rate,
            'n_uncertainty_samples': len(all_unc_array),
            'per_episode_mean_uncertainty': per_ep_means,
            'per_episode_success': per_ep_success,
            'estimator_params': {
                'n_samples': args.n_samples,
                'radius': args.radius,
                'alpha': args.alpha,
            },
            'all_uncertainties': all_unc_array.tolist(),
        }, f, indent=2)
    print(f"threshold -> {out_path}")


if __name__ == '__main__':
    main()
