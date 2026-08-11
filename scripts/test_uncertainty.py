#!/usr/bin/env python
"""
Test script for HITL Uncertainty Estimator.

Tests the uncertainty estimation on a trained checkpoint.
"""

import sys
import os
import pathlib

ROOT_DIR = str(pathlib.Path(__file__).parent.parent)
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import torch
import numpy as np
import hydra
from omegaconf import OmegaConf
from diffusion_policy.workspace.train_diffusion_transformer_hybrid_workspace import TrainDiffusionTransformerHybridWorkspace
from diffusion_policy.uncertainty import UncertaintyEstimator

def load_checkpoint(ckpt_path):
    """Load trained policy from checkpoint."""
    print(f"Loading checkpoint from: {ckpt_path}")

    # Load checkpoint
    payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = payload['cfg']

    # Create workspace
    workspace = TrainDiffusionTransformerHybridWorkspace(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    # Get policy and normalizer
    policy = workspace.model
    policy.eval()

    # Get normalizer from dataset
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    normalizer = dataset.get_normalizer()

    return policy, normalizer, cfg

def test_uncertainty_estimator(ckpt_path, device='cuda:0'):
    """Test uncertainty estimator on a checkpoint."""

    # Load policy
    policy, normalizer, cfg = load_checkpoint(ckpt_path)
    policy = policy.to(device)

    print(f"\n{'='*60}")
    print("Policy loaded successfully")
    print(f"Model parameters: {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M")
    print(f"{'='*60}\n")

    # Create uncertainty estimator
    print("Creating uncertainty estimator...")
    estimator = UncertaintyEstimator(
        policy=policy,
        normalizer=normalizer['action'],
        n_samples=100,
        radius=0.05,
        alpha=0.1,
        mode_candidates=[1, 2, 3, 4, 5],
        device=device
    )
    print("✓ Uncertainty estimator created\n")

    # Create a mock observation for testing
    print("Testing with mock observation...")
    obs_dict = {
        'robot0_eef_pos': np.array([0.0, 0.0, 0.9]),  # Mock ee position
        'robot0_eef_quat': np.array([1.0, 0.0, 0.0, 0.0]),  # Mock quaternion
        'robot0_gripper_qpos': np.array([0.0, 0.0]),  # Mock gripper
        'agentview_image': np.random.randint(0, 255, (84, 84, 3), dtype=np.uint8),
        'robot0_eye_in_hand_image': np.random.randint(0, 255, (84, 84, 3), dtype=np.uint8),
    }

    # Estimate uncertainty
    print("Computing uncertainty...")
    try:
        uncertainty = estimator.estimate(obs_dict)
        print(f"✓ Uncertainty computed successfully: {uncertainty:.6f}\n")

        # Test multiple times to see variance
        print("Testing uncertainty estimation 5 times:")
        uncertainties = []
        for i in range(5):
            u = estimator.estimate(obs_dict)
            uncertainties.append(u)
            print(f"  Trial {i+1}: {u:.6f}")

        print(f"\nMean: {np.mean(uncertainties):.6f}")
        print(f"Std:  {np.std(uncertainties):.6f}")

        return True

    except Exception as e:
        print(f"✗ Error during uncertainty estimation:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use')
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("HITL Uncertainty Estimator Test")
    print(f"{'='*60}\n")

    success = test_uncertainty_estimator(args.checkpoint, args.device)

    if success:
        print(f"\n{'='*60}")
        print("✓ All tests passed!")
        print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print("✗ Tests failed")
        print(f"{'='*60}\n")
        sys.exit(1)
