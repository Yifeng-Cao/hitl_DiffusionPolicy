#!/usr/bin/env python
"""
Rollout one episode and produce an mp4 with per-step uncertainty annotation.

- Each chunk = n_action_steps env steps
- Uncertainty is computed once per chunk (cheap) and shown on every frame inside that chunk
- Output: mp4 with text overlay (step / chunk / ee_pos / uncertainty), EE trail, success badge
"""

import sys
import os
import pathlib

ROOT_DIR = str(pathlib.Path(__file__).parent.parent)
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import argparse
import json
import collections
import numpy as np
import torch
import cv2
import hydra
import matplotlib
import matplotlib.cm as cm

import robomimic.utils.file_utils as FileUtils

from diffusion_policy.workspace.train_diffusion_transformer_hybrid_workspace import \
    TrainDiffusionTransformerHybridWorkspace
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env_runner.robomimic_image_runner import create_env
from diffusion_policy.uncertainty import UncertaintyEstimator


def load_policy(ckpt_path, device):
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


def build_env(cfg, render_obs_key='agentview_image', env_variant=None):
    """Build a non-MultiStepWrapper single env so we get a frame per env step.

    Args:
        env_variant: None (default cube), 'nut', 'square_nut', or 'hammer'
    """
    if env_variant is not None:
        # Use custom lift variant instead of default Lift
        from diffusion_policy.env.robomimic.lift_variants import LiftHammer, LiftNut, LiftSquareNut

        variant_map = {
            'nut': LiftNut,
            'square_nut': LiftSquareNut,
            'hammer': LiftHammer,
        }
        if env_variant not in variant_map:
            raise ValueError(f"Unknown env_variant: {env_variant}. Choose from {list(variant_map.keys())}")

        EnvCls = variant_map[env_variant]
        raw_env = EnvCls(
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=84,
            camera_widths=84,
            use_object_obs=False,
            control_freq=20,
            horizon=400,
        )

        class _EnvAdapter:
            """Thin adapter to make raw robosuite env compatible with RobomimicImageWrapper."""
            def __init__(self, env):
                self.env = env
            def _convert_obs(self, obs):
                """Convert robosuite obs format to robomimic format (images: HWC uint8 -> CHW float [0,1])."""
                out = {}
                for k, v in obs.items():
                    if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[2] == 3:
                        # Image: (H, W, C) uint8 -> (C, H, W) float [0,1]
                        out[k] = v.transpose(2, 0, 1).astype(np.float32) / 255.0
                    else:
                        out[k] = v
                return out
            def reset(self):
                obs = self.env.reset()
                return self._convert_obs(obs)
            def reset_to(self, state):
                return self._convert_obs(self.env.reset())
            def get_observation(self):
                return self._convert_obs(self.env._get_observations())
            def step(self, action):
                obs, reward, done, info = self.env.step(action)
                return self._convert_obs(obs), reward, done, info
            def get_state(self):
                return {"states": self.env.sim.get_state().flatten()}
            @property
            def sim(self):
                return self.env.sim
            @property
            def hard_reset(self):
                return self.env.hard_reset
            @hard_reset.setter
            def hard_reset(self, val):
                self.env.hard_reset = val

        adapter = _EnvAdapter(raw_env)
        adapter.hard_reset = False
        return RobomimicImageWrapper(
            env=adapter,
            shape_meta=cfg.task.shape_meta,
            init_state=None,
            render_obs_key=render_obs_key,
        ), False  # delta action

    # Default: use dataset env_meta (original cube)
    dataset_path = os.path.expanduser(cfg.task.dataset_path)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    env_meta['env_kwargs']['use_object_obs'] = False
    abs_action = cfg.task.get('abs_action', False)
    if abs_action:
        env_meta['env_kwargs']['controller_configs']['control_delta'] = False
    robomimic_env = create_env(env_meta=env_meta, shape_meta=cfg.task.shape_meta)
    robomimic_env.env.hard_reset = False
    return RobomimicImageWrapper(
        env=robomimic_env,
        shape_meta=cfg.task.shape_meta,
        init_state=None,
        render_obs_key=render_obs_key,
    ), abs_action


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


def project_xyz_to_pixel(xyz, sim, H=84, W=84, cam_name='agentview'):
    fovy = sim.model.cam_fovy[sim.model.camera_name2id(cam_name)]
    cam_pos = sim.data.get_camera_xpos(cam_name)
    cam_mat = sim.data.get_camera_xmat(cam_name)
    rel = xyz - cam_pos
    cam_rel = cam_mat.T @ rel
    if cam_rel[2] >= 0:
        return None
    f = 0.5 * H / np.tan(0.5 * np.deg2rad(fovy))
    u = W / 2.0 + f * (-cam_rel[0]) / (-cam_rel[2])
    v = H / 2.0 - f * (cam_rel[1]) / (-cam_rel[2])
    return float(u), float(v)


def annotate(frame_rgb, step, chunk_idx, ee_pos, unc, success,
             trail, cmap, unc_norm, bar_max):
    UPSCALE = 8
    H, W = frame_rgb.shape[:2]
    big = cv2.resize(frame_rgb, (W * UPSCALE, H * UPSCALE), interpolation=cv2.INTER_NEAREST)
    bH, bW = big.shape[:2]

    if len(trail) >= 2:
        pts_big = np.array([(p[0] * UPSCALE, p[1] * UPSCALE) for p in trail], dtype=np.int32)
        for i in range(1, len(pts_big)):
            u = trail[i][2]
            norm_val = unc_norm(u)  # [0, 1]
            r, g, b, _ = cmap(norm_val)
            color_bgr = (int(255 * b), int(255 * g), int(255 * r))
            cv2.line(big, tuple(pts_big[i - 1]), tuple(pts_big[i]), color_bgr, 3, cv2.LINE_AA)
        # Current position marker
        cv2.circle(big, tuple(pts_big[-1]), 6, (0, 255, 255), -1)
        cv2.circle(big, tuple(pts_big[-1]), 6, (0, 0, 0), 1, cv2.LINE_AA)

    overlay = big.copy()
    panel_h = 140
    cv2.rectangle(overlay, (0, 0), (bW, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, big, 0.45, 0, big)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 28
    cv2.putText(big, f"step {step}   chunk {chunk_idx}", (12, y), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    y += 28
    cv2.putText(big, f"ee xyz = [{ee_pos[0]:+.3f}, {ee_pos[1]:+.3f}, {ee_pos[2]:+.3f}]",
                (12, y), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    y += 28
    unc_str = f"uncertainty = {unc:.5f}" if not np.isnan(unc) else "uncertainty = N/A"
    cv2.putText(big, unc_str, (12, y), font, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    if success:
        cv2.putText(big, "REWARD = 1", (bW - 220, 30), font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # Uncertainty bar
    bx0, bx1 = 12, bW - 12
    by0, by1 = panel_h - 22, panel_h - 10
    cv2.rectangle(big, (bx0, by0), (bx1, by1), (200, 200, 200), 1, cv2.LINE_AA)
    if not np.isnan(unc) and bar_max > 0:
        frac = max(0.0, min(1.0, unc / bar_max))
        fill_x = int(bx0 + (bx1 - bx0) * frac)
        # Color the bar with the same cmap
        r, g, b, _ = cmap(frac)
        bar_color = (int(255 * b), int(255 * g), int(255 * r))
        cv2.rectangle(big, (bx0 + 1, by0 + 1), (fill_x, by1 - 1), bar_color, -1)

    return big


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=100000)
    parser.add_argument('--output_dir', type=str, default='data/uncertainty_viz')
    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--radius', type=float, default=0.05)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--max_steps', type=int, default=400)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--stop_on_success', action='store_true', default=True,
                        help='Stop rollout immediately once reward=1 is observed (default: True)')
    parser.add_argument('--no_stop_on_success', dest='stop_on_success', action='store_false',
                        help='Disable early stop on success; rollout runs to max_steps')
    parser.add_argument('--env_variant', type=str, default=None,
                        choices=['nut', 'square_nut', 'hammer'],
                        help='Replace cube with a different object (OOD test)')
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"[1/4] loading: {args.checkpoint}")
    policy, normalizer, cfg = load_policy(args.checkpoint, device)
    n_obs_steps = cfg.n_obs_steps
    n_action_steps = cfg.n_action_steps
    print(f"      n_obs_steps={n_obs_steps}  n_action_steps={n_action_steps}  horizon={cfg.horizon}")

    print("[2/4] building env")
    if args.env_variant:
        print(f"      env_variant={args.env_variant} (OOD object)")
    env, abs_action = build_env(cfg, env_variant=args.env_variant)
    rot_t = None
    if abs_action:
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        rot_t = RotationTransformer('axis_angle', 'rotation_6d')

    estimator = UncertaintyEstimator(
        policy=policy,
        normalizer=normalizer['action'],
        n_samples=args.n_samples,
        radius=args.radius,
        alpha=args.alpha,
        device=device,
    )

    print(f"[3/4] reset seed={args.seed}")
    env.seed(args.seed)
    obs = env.reset()
    policy.reset()
    sim = env.env.env.sim

    obs_deque = collections.deque(maxlen=n_obs_steps)
    for _ in range(n_obs_steps):
        obs_deque.append(obs)

    cmap = matplotlib.colormaps.get_cmap('RdYlGn_r')  # green(low) -> yellow(mid) -> red(high)
    # Fixed thresholds: <0.001 green, 0.001-0.002 yellow, >0.002 red
    unc_norm = matplotlib.colors.Normalize(vmin=0.001, vmax=0.002)
    bar_max = 0.002
    raw_frames = []  # pass 1: collect raw data; pass 2: render with global norm
    timesteps = []
    unc_history = []
    trail = []
    step, chunk_idx, success = 0, 0, False
    done = False
    last_action = None  # for passing to uncertainty estimator

    print(f"[4/4] rollout (max_steps={args.max_steps}, stop_on_success={args.stop_on_success})")
    while not done and step < args.max_steps:
        if args.stop_on_success and success:
            break
        single_obs = {k: obs_deque[-1][k] for k in obs_deque[-1]}

        try:
            unc_value = estimator.estimate(
                obs_dict=single_obs,
                obs_history=list(obs_deque),
                last_action=last_action,
            )
        except Exception as e:
            print(f"  chunk {chunk_idx} unc error: {e}")
            unc_value = float('nan')

        ee_at_chunk_start = single_obs['robot0_eef_pos'].copy()
        timesteps.append({
            'chunk_idx': chunk_idx,
            'step_at_chunk_start': step,
            'ee_pos_at_chunk_start': ee_at_chunk_start.tolist(),
            'uncertainty': float(unc_value),
        })
        if not np.isnan(unc_value):
            unc_history.append(unc_value)

        obs_dict_b = {}
        for k in single_obs:
            stack = np.stack([obs_deque[i][k] for i in range(n_obs_steps)], axis=0)
            obs_dict_b[k] = torch.from_numpy(stack).float().to(device).unsqueeze(0)

        with torch.no_grad():
            action_dict = policy.predict_action(obs_dict_b)
        action_np = action_dict['action'].detach().cpu().numpy()[0]
        if abs_action:
            action_np = undo_rotation_transform_action(action_np, rot_t)

        for k in range(min(n_action_steps, action_np.shape[0])):
            if step >= args.max_steps:
                break
            obs, reward, done, info = env.step(action_np[k])
            obs_deque.append(obs)
            last_action = action_np[k].copy()  # remember last executed action
            if reward > 0.5:
                success = True

            ee_now = obs['robot0_eef_pos']
            pix = project_xyz_to_pixel(ee_now, sim)
            if pix is not None:
                trail.append((pix[0], pix[1], unc_value if not np.isnan(unc_value) else 0.0))
                if len(trail) > 80:
                    trail = trail[-80:]

            frame_chw = obs['agentview_image']
            frame_hwc = np.moveaxis(frame_chw, 0, -1)
            if frame_hwc.dtype != np.uint8:
                frame_hwc = (frame_hwc * 255).astype(np.uint8)
            # Fix potential vertical flip for variant envs
            if args.env_variant is not None:
                frame_hwc = np.flipud(frame_hwc).copy()
            # Pass 1: just store raw frame + metadata for later rendering
            raw_frames.append((frame_hwc.copy(), step, chunk_idx, ee_now.copy(), unc_value, success, list(trail)))
            step += 1
            if done or (args.stop_on_success and success):
                break

        if chunk_idx <= 3 or chunk_idx % 5 == 0:
            print(f"  chunk {chunk_idx:3d}  step {step:3d}  unc={unc_value:.5f}  success={success}")
        chunk_idx += 1

        if args.stop_on_success and success:
            print(f"  stop_on_success: terminating at step {step} (reward=1)")
            break

    print(f"finished: steps={step}  chunks={chunk_idx}  success={success}")

    if len(raw_frames) == 0:
        print("no frames produced, aborting")
        return

    # Pass 2: render all frames with fixed uncertainty thresholds
    all_uncs = [t['uncertainty'] for t in timesteps if not np.isnan(t['uncertainty'])]
    if len(all_uncs) == 0:
        print("no valid uncertainty values, aborting")
        return
    print(f"  uncertainty range: [{min(all_uncs):.6f}, {max(all_uncs):.6f}]  (colormap: <0.001=green, 0.001-0.002=yellow, >0.002=red)")

    print(f"  rendering {len(raw_frames)} frames...")
    frames = []
    for (frame_hwc, s, ci, ee, unc, succ, tr) in raw_frames:
        annotated = annotate(frame_hwc, s, ci, ee, unc, succ, tr, cmap, unc_norm, bar_max)
        frames.append(annotated)

    fH, fW = frames[0].shape[:2]
    video_path = out_dir / f'episode_seed{args.seed}_video.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, args.fps, (fW, fH))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"video -> {video_path}  ({len(frames)} frames @ {args.fps}fps, {fW}x{fH})")

    json_path = out_dir / f'episode_seed{args.seed}_video.json'
    with open(json_path, 'w') as f:
        json.dump({
            'seed': args.seed,
            'checkpoint': args.checkpoint,
            'success': success,
            'n_chunks': chunk_idx,
            'n_steps': step,
            'n_obs_steps': n_obs_steps,
            'n_action_steps': n_action_steps,
            'timesteps': timesteps,
        }, f, indent=2)
    print(f"meta -> {json_path}")


if __name__ == '__main__':
    main()
