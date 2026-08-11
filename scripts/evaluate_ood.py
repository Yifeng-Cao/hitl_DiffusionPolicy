#!/usr/bin/env python
"""
Compare uncertainty distributions between in-distribution (ID) and
out-of-distribution (OOD) rollouts produced by rollout_with_uncertainty.py.

Typical usage (after running rollout_with_uncertainty.py on ID and OOD env variants):

    python scripts/evaluate_ood.py \\
        --id_json     data/uncertainty_viz/episode_seed100000_video.json \\
        --ood_json    data/uncertainty_viz/episode_seed100000_NUT_video.json \\
        --ood_label   "LiftNut" \\
        --output_png  data/uncertainty_viz/cube_vs_nut.png

You can also quickly verify the OOD Lift variants work on your machine:

    python scripts/evaluate_ood.py --verify_envs
"""

import sys
import pathlib
import json
import argparse
import numpy as np

sys.path.append(str(pathlib.Path(__file__).parent.parent))


def verify_envs():
    """Smoke test for the three OOD Lift variants."""
    from diffusion_policy.env.robomimic.lift_variants import (
        LiftHammer, LiftNut, LiftSquareNut,
    )

    for name, cls in [("LiftNut", LiftNut),
                      ("LiftHammer", LiftHammer),
                      ("LiftSquareNut", LiftSquareNut)]:
        print(f"Creating {name}...")
        env = cls(
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names="agentview",
            camera_heights=84,
            camera_widths=84,
            use_object_obs=False,
        )
        obs = env.reset()
        img = obs["agentview_image"]
        print(f"  reset OK! agentview_image shape={img.shape}, "
              f"range=[{img.min():.2f}, {img.max():.2f}]")
        action = np.zeros(env.action_spec[0].shape)
        _, reward, _, _ = env.step(action)
        print(f"  step  OK! reward={reward:.3f}")
        env.close()

    print("\nAll 3 Lift variants work!")


def compare(id_json, ood_json, id_label, ood_label, output_png, title_suffix):
    import matplotlib.pyplot as plt

    with open(id_json) as f:
        id_data = json.load(f)
    with open(ood_json) as f:
        ood_data = json.load(f)

    id_uncs = np.array([t['uncertainty'] for t in id_data['timesteps']])
    ood_uncs = np.array([t['uncertainty'] for t in ood_data['timesteps']])

    id_q95 = np.quantile(id_uncs, 0.95)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: timeseries
    ax = axes[0]
    ax.plot(id_uncs, label=f'{id_label} (ID)',
            color='tab:blue', linewidth=1.5, alpha=0.9)
    ax.plot(ood_uncs, label=f'{ood_label} (OOD)',
            color='tab:red', linewidth=1.5, alpha=0.9)
    ax.axhline(id_q95, linestyle='--', color='tab:blue', alpha=0.5,
               label=f'{id_label} 95% quantile = {id_q95:.4f}')
    ax.set_xlabel('step')
    ax.set_ylabel('uncertainty')
    title = f'Uncertainty per step: {id_label} (ID) vs {ood_label} (OOD)'
    if title_suffix:
        title += f'\n{title_suffix}'
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_yscale('log')

    # Right: histogram
    ax = axes[1]
    lo = max(1e-5, min(id_uncs.min(), ood_uncs.min()))
    hi = max(id_uncs.max(), ood_uncs.max())
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)
    ax.hist(id_uncs, bins=bins, alpha=0.5, color='tab:blue',
            label=f'{id_label} (n={len(id_uncs)}, median={np.median(id_uncs):.4f})')
    ax.hist(ood_uncs, bins=bins, alpha=0.5, color='tab:red',
            label=f'{ood_label} (n={len(ood_uncs)}, median={np.median(ood_uncs):.4f})')
    ax.axvline(id_q95, linestyle='--', color='tab:blue', alpha=0.7,
               label=f'{id_label} 95% quantile')
    ax.set_xlabel('uncertainty')
    ax.set_ylabel('count')
    ax.set_xscale('log')
    ax.set_title(f'Uncertainty distribution: {id_label} vs {ood_label}')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    output_png = pathlib.Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'saved: {output_png}')

    # Summary table
    print()
    print('=' * 70)
    print(f'SUMMARY: {id_label} (ID) vs {ood_label} (OOD)')
    print('=' * 70)
    print(f'{"metric":<18} {id_label:>14} {ood_label:>14} {"ratio":>10}')
    print('-' * 70)
    for name, id_v, ood_v in [
        ("min",          id_uncs.min(),            ood_uncs.min()),
        ("median",       np.median(id_uncs),       np.median(ood_uncs)),
        ("mean",         id_uncs.mean(),           ood_uncs.mean()),
        ("95% quantile", np.quantile(id_uncs, 0.95), np.quantile(ood_uncs, 0.95)),
        ("max",          id_uncs.max(),            ood_uncs.max()),
    ]:
        ratio = ood_v / id_v if id_v > 0 else float('nan')
        print(f'{name:<18} {id_v:>14.6f} {ood_v:>14.6f} {ratio:>9.2f}x')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify_envs', action='store_true',
                        help='Smoke test the three Lift OOD variants and exit')
    parser.add_argument('--id_json', type=str,
                        help='Path to in-distribution rollout json '
                             '(produced by rollout_with_uncertainty.py)')
    parser.add_argument('--ood_json', type=str,
                        help='Path to out-of-distribution rollout json')
    parser.add_argument('--id_label', type=str, default='ID',
                        help='Label for in-distribution rollout')
    parser.add_argument('--ood_label', type=str, default='OOD',
                        help='Label for out-of-distribution rollout')
    parser.add_argument('--output_png', type=str,
                        default='data/uncertainty_viz/id_vs_ood.png')
    parser.add_argument('--title_suffix', type=str, default='',
                        help='Optional extra line to append to the plot title')
    args = parser.parse_args()

    if args.verify_envs:
        verify_envs()
        return

    if not args.id_json or not args.ood_json:
        parser.error("--id_json and --ood_json are required (unless --verify_envs)")
    compare(args.id_json, args.ood_json, args.id_label, args.ood_label,
            args.output_png, args.title_suffix)


if __name__ == '__main__':
    main()
