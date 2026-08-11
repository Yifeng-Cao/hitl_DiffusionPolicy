"""
Vector field sampling for uncertainty estimation.

Samples action candidates around the current end-effector pose and constructs
normalized action inputs for the diffusion policy noise prediction network.
"""

import numpy as np
import torch
from typing import Dict, Optional
from diffusion_policy.model.common.normalizer import LinearNormalizer


def sample_uniform_in_ball(center: np.ndarray, radius: float, n_samples: int,
                          rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Uniformly sample points within a 3D ball using rejection sampling.

    Args:
        center: [3] array, center of the ball (xyz in meters)
        radius: scalar, radius of the ball (in meters)
        n_samples: number of samples to generate
        rng: numpy random generator (if None, uses default)

    Returns:
        samples: [n_samples, 3] array of xyz positions
    """
    if rng is None:
        rng = np.random.default_rng()

    samples = []
    while len(samples) < n_samples:
        # Sample from cube [-r, r]^3
        candidate = rng.uniform(-radius, radius, size=3)
        # Accept if inside ball
        if np.linalg.norm(candidate) <= radius:
            samples.append(center + candidate)

    return np.array(samples)


def construct_action_samples(
    obs_dict: Dict[str, np.ndarray],
    n_samples: int,
    radius: float,
    normalizer: LinearNormalizer,
    device: torch.device,
    rng: Optional[np.random.Generator] = None,
    last_action: Optional[np.ndarray] = None
) -> torch.Tensor:
    """
    Construct action samples for vector field estimation.

    Samples xyz positions around current end-effector pose, then constructs
    full 7-DoF actions (xyz + axis-angle + gripper) by keeping orientation
    and gripper state fixed at current values.

    Args:
        obs_dict: observation dictionary containing:
            - 'robot0_eef_pos': [3] current ee xyz (meters)
            - 'robot0_eef_quat': [4] current ee quaternion
            - 'robot0_gripper_qpos': [2] current gripper state
        n_samples: number of action samples to generate
        radius: sampling radius around current ee pose (meters)
        normalizer: action normalizer (maps raw actions to [-1, 1])
        device: torch device
        rng: numpy random generator
        last_action: [7] last executed action (xyz + axis_angle + gripper).
                     If provided, axis_angle and gripper are taken from here.

    Returns:
        action_samples: [n_samples, 1, action_dim] normalized action tensor
    """
    ee_pos = obs_dict['robot0_eef_pos']  # [3]

    # Sample xyz positions around current ee
    xyz_samples = sample_uniform_in_ball(ee_pos, radius, n_samples, rng)  # [n_samples, 3]

    # Axis-angle: use last_action if available, otherwise convert from obs quat
    if last_action is not None and len(last_action) >= 6:
        # last_action layout: [xyz(3), axis_angle(3), gripper(1)]
        axis_angle = np.tile(last_action[3:6], (n_samples, 1))  # [n_samples, 3]
    elif 'robot0_eef_quat' in obs_dict:
        # Convert quaternion to axis-angle
        from scipy.spatial.transform import Rotation
        quat = obs_dict['robot0_eef_quat']  # [4], scalar-first (w,x,y,z) in robomimic
        # scipy expects (x,y,z,w)
        quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
        aa = Rotation.from_quat(quat_xyzw).as_rotvec()  # [3]
        axis_angle = np.tile(aa, (n_samples, 1))
    else:
        axis_angle = np.zeros((n_samples, 3))

    # Gripper: use last_action if available, otherwise default to -1 (open)
    if last_action is not None and len(last_action) >= 7:
        gripper_val = last_action[6]
    else:
        gripper_val = -1.0  # default: open
    gripper = np.full((n_samples, 1), gripper_val)

    # Construct full actions: [xyz, axis_angle, gripper]
    actions = np.concatenate([xyz_samples, axis_angle, gripper], axis=1)  # [n_samples, 7]

    # Normalize actions
    actions_normalized = normalizer.normalize(actions)  # [n_samples, 7]

    # Convert to numpy if it's a tensor
    if isinstance(actions_normalized, torch.Tensor):
        actions_normalized = actions_normalized.detach().cpu().numpy()

    # Add horizon dimension (horizon=1 for single-step actions)
    actions_normalized = actions_normalized[:, np.newaxis, :]  # [n_samples, 1, 7]

    # Convert to torch tensor
    action_samples = torch.from_numpy(actions_normalized).float().to(device)

    return action_samples
