"""
Top-level uncertainty estimator interface.

Provides a clean API for estimating policy uncertainty at a given observation
by constructing a denoising vector field and computing GMM-based uncertainty.
"""

import torch
import numpy as np
from typing import Dict, Optional
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.uncertainty.vector_field_sampler import construct_action_samples
from diffusion_policy.uncertainty.gmm_uncertainty import compute_uncertainty


class UncertaintyEstimator:
    """
    Estimates policy uncertainty via denoising vector field analysis.

    Given an observation, samples action candidates around the current end-effector
    pose, feeds them through the diffusion policy's noise prediction network at k=0,
    and computes uncertainty from the resulting vector field using GMM fitting.

    This implements the method from:
    "Uncertainty Comes for Free: Human-in-the-Loop Policies with Diffusion Models"
    """

    def __init__(
        self,
        policy,
        normalizer: LinearNormalizer,
        n_samples: int = 100,
        radius: float = 0.05,
        alpha: float = 0.1,
        mode_candidates: list = [1, 2, 3, 4, 5],
        random_state: int = 42,
        device: Optional[torch.device] = None
    ):
        """
        Args:
            policy: trained diffusion policy with noise_pred_net attribute
            normalizer: action normalizer (maps raw actions to [-1, 1])
            n_samples: number of action samples for vector field (default 100)
            radius: sampling radius around current ee pose in meters (default 0.05)
            alpha: weighting coefficient for intra-mode variance (default 0.1)
            mode_candidates: list of GMM mode numbers to try (default [1,2,3,4,5])
            random_state: random seed for reproducibility
            device: torch device (if None, uses policy's device)
        """
        self.policy = policy
        self.normalizer = normalizer
        self.n_samples = n_samples
        self.radius = radius
        self.alpha = alpha
        self.mode_candidates = mode_candidates
        self.random_state = random_state
        self.device = device if device is not None else next(policy.parameters()).device
        self.rng = np.random.default_rng(random_state)

    def estimate(self, obs_dict: Dict[str, np.ndarray],
                 obs_history: list = None,
                 last_action: np.ndarray = None) -> float:
        """
        Estimate uncertainty for a single observation.

        Args:
            obs_dict: current observation dictionary containing:
                - 'robot0_eef_pos': [3] current ee xyz (meters)
                - 'robot0_eef_quat': [4] current ee quaternion
                - 'robot0_gripper_qpos': [2] current gripper state
                - image observations (handled by policy's obs encoder)
            obs_history: list of obs_dicts (length >= n_obs_steps) for temporal context.
                        If None, current obs is repeated n_obs_steps times.
            last_action: [action_dim] last executed action (raw, unnormalized).
                        Used for axis_angle and gripper in action sample construction.

        Returns:
            uncertainty: scalar uncertainty value
        """
        # 1. Construct action samples around current ee pose
        action_samples = construct_action_samples(
            obs_dict=obs_dict,
            n_samples=self.n_samples,
            radius=self.radius,
            normalizer=self.normalizer,
            device=self.device,
            rng=self.rng,
            last_action=last_action
        )  # [n_samples, 1, action_dim]

        # 2. Prepare observation for policy
        To = self.policy.n_obs_steps

        # Use obs_history if provided, otherwise repeat current obs
        if obs_history is not None and len(obs_history) >= To:
            obs_list = list(obs_history)[-To:]
        else:
            obs_list = [obs_dict] * To

        # Stack obs into [1, To, ...] tensors
        obs_dict_torch = {}
        keys = obs_list[0].keys()
        for key in keys:
            frames = []
            for obs_t in obs_list:
                val = obs_t[key]
                if not isinstance(val, np.ndarray):
                    continue
                tensor = torch.from_numpy(val).float().to(self.device)
                if tensor.ndim == 3:
                    # Image: might be (C,H,W) or (H,W,C)
                    if tensor.shape[-1] == 3 and tensor.shape[0] != 3:
                        tensor = tensor.permute(2, 0, 1)
                    if tensor.max() > 1.5:
                        tensor = tensor / 255.0
                frames.append(tensor)
            if len(frames) == To:
                obs_dict_torch[key] = torch.stack(frames, dim=0).unsqueeze(0)  # [1, To, ...]

        # 3. Get observation encoding using policy's normalizer and encoder
        with torch.no_grad():
            nobs = self.policy.normalizer.normalize(obs_dict_torch)

            this_nobs = {}
            for key, value in nobs.items():
                this_nobs[key] = value[:, :To, ...].reshape(-1, *value.shape[2:])

            obs_features = self.policy.obs_encoder(this_nobs)
            obs_cond = obs_features.reshape(1, To, -1)
            obs_cond = obs_cond.repeat(self.n_samples, 1, 1)

        # 4. Call noise prediction network at k=0
        horizon = self.policy.horizon
        # For horizon=1 models, action_samples is already [N, 1, D] — use directly.
        # For horizon>1 models, repeat single-step action across horizon.
        if horizon == 1:
            action_input = action_samples  # [N, 1, D]
        else:
            action_input = action_samples.repeat(1, horizon, 1)  # [N, horizon, D]

        timestep = torch.zeros(self.n_samples, dtype=torch.long, device=self.device)

        with torch.no_grad():
            noise_pred = self.policy.model(
                action_input,
                timestep,
                cond=obs_cond
            )  # [N, horizon, action_dim]

        # 5. Extract xyz components from the FIRST step as 3D vectors
        vectors = noise_pred[:, 0, :3].cpu().numpy()  # [n_samples, 3]

        # 6. Compute uncertainty via GMM
        uncertainty, gmm = compute_uncertainty(
            vectors=vectors,
            alpha=self.alpha,
            mode_candidates=self.mode_candidates,
            random_state=self.random_state
        )

        return uncertainty

    def estimate_batch(self, obs_dict_batch: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Estimate uncertainty for a batch of observations.

        Args:
            obs_dict_batch: observation dictionary with batch dimension

        Returns:
            uncertainties: [batch_size] array of uncertainty values
        """
        batch_size = len(next(iter(obs_dict_batch.values())))
        uncertainties = np.zeros(batch_size)

        for i in range(batch_size):
            # Extract single observation
            obs_dict = {k: v[i] for k, v in obs_dict_batch.items()}
            uncertainties[i] = self.estimate(obs_dict)

        return uncertainties

    def _prepare_obs(self, obs_dict: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        """
        Convert observation dict from numpy to torch and add batch dimension.

        Args:
            obs_dict: observation dictionary with numpy arrays

        Returns:
            obs_dict_torch: observation dictionary with torch tensors
        """
        obs_dict_torch = {}
        for key, value in obs_dict.items():
            if isinstance(value, np.ndarray):
                # Add batch dimension and convert to torch
                tensor = torch.from_numpy(value).float().to(self.device)
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)  # [1, ...]
                elif tensor.ndim == 3:  # Image: [H, W, C]
                    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
                obs_dict_torch[key] = tensor
            else:
                obs_dict_torch[key] = value

        return obs_dict_torch
