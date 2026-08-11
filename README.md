# Uncertainty Comes for Free: Human-in-the-Loop Policies with Diffusion Models

Open-source code for the paper **"Uncertainty Comes for Free: Human-in-the-Loop
Policies with Diffusion Models"** (Zhanpeng He\*, Yifeng Cao\*, Matei Ciocarlie;
arXiv [2503.01876](https://arxiv.org/abs/2503.01876)).

> The trained noise prediction network of a diffusion policy already contains
> everything we need for uncertainty estimation. Sample candidate end-effector
> poses around the current state, pass them as "clean actions" to the noise
> prediction network at timestep k=0, and treat the resulting predicted noise
> vectors as a local score field. Fit a GMM, measure inter-mode divergence and
> intra-mode variance — that's the uncertainty. No second model, no retraining,
> no extra forward passes beyond one ε_θ call per sample.

The repo builds on top of [Diffusion Policy (Chi et al., 2023)][dp-upstream].
The uncertainty logic lives in [`diffusion_policy/uncertainty/`](diffusion_policy/uncertainty/);
everything under `diffusion_policy/` that isn't that module is upstream code
that we've kept largely intact.

[dp-upstream]: https://github.com/columbia-ai-robotics/diffusion_policy

---

## What this release contains

1. **The uncertainty estimator** (`diffusion_policy/uncertainty/`): three files
   implementing action-space sampling, single-step ε_θ evaluation, GMM fitting
   (best-mode-count via BIC over `{1,…,5}`), and the paper's
   `D(V) + α·Var_g(V)` metric.
2. **A validated training recipe** for robomimic Lift with delta actions that
   reaches `test_mean_score=1.000` by epoch 150 on a single A100.
3. **Three OOD Lift variants** (swap the cube for a nut, square nut, or hammer)
   as a reproducible toy OOD benchmark.
4. **End-to-end scripts** for training, single-episode rollout with per-step
   uncertainty visualization (MP4 + JSON), threshold calibration over N
   validation-like rollouts, and ID-vs-OOD uncertainty comparison plots.

## What this release does *not* contain (deferred)

The paper describes a full HITL loop — detect high-uncertainty states,
request operator takeover, collect the intervention data, and fine-tune —
as well as real-robot experiments. Only the **uncertainty-estimation** half of
that pipeline is implemented here. A later release will add:

- Intervention-triggered rollout in the env (scripted expert or teleop hook).
- Fine-tuning workspace with 50/50 `D_train` / `D_ft` minibatching.
- Real-robot deployment guide.

---

## Quick start

Once installed ([docs/install.md](docs/install.md)):

```bash
# 1. Train (800 epochs, ~12-18h on A100; success rate reaches ~1.0 by epoch 150)
bash scripts/train.sh full

# 2. Visualize one rollout with per-step uncertainty overlay (MP4 + JSON)
python scripts/rollout_with_uncertainty.py \
    --checkpoint data/outputs/<date>/<run>/checkpoints/epoch=0150-test_mean_score=1.000.ckpt \
    --seed 100000 \
    --output_dir data/uncertainty_viz

# 3. Calibrate a 95% intervention threshold from 50 held-out rollouts
python scripts/calibrate_threshold.py \
    --checkpoint data/outputs/<date>/<run>/checkpoints/epoch=0150-test_mean_score=1.000.ckpt \
    --n_episodes 50 \
    --quantile 0.95 \
    --output_json data/uncertainty_viz/threshold.json

# 4. Compare in-distribution (cube) vs out-of-distribution (nut) uncertainty
python scripts/rollout_with_uncertainty.py --checkpoint ... --seed 100000 \
    --env_variant nut --output_dir data/uncertainty_viz
python scripts/evaluate_ood.py \
    --id_json  data/uncertainty_viz/episode_seed100000_video.json \
    --ood_json data/uncertainty_viz/episode_seed100000_NUT_video.json \
    --ood_label LiftNut \
    --output_png data/uncertainty_viz/id_vs_ood.png
```

A minimal smoke test (2 epochs, ~5 minutes):

```bash
MODE=smoke bash scripts/train.sh
```

---

## Install

See [docs/install.md](docs/install.md). The stack we validate is Python 3.11 +
PyTorch 2.9 + CUDA 12.4 + robosuite 1.5 + robomimic 0.3. A handful of shims for
third-party packages are required — the install doc walks through all of them.

---

## Repository layout

```
.
├── diffusion_policy/                 # Upstream DP code (Chi et al., 2023) + our additions
│   ├── uncertainty/                  # *** our contribution ***
│   │   ├── vector_field_sampler.py       ε_θ input construction (action-space sampling)
│   │   ├── gmm_uncertainty.py            GMM fit (BIC over 1..5 modes) + D(V)+α·Var_g(V)
│   │   ├── uncertainty_estimator.py      high-level API
│   │   └── __init__.py
│   ├── env/robomimic/
│   │   ├── robomimic_image_wrapper.py    (upstream)
│   │   └── lift_variants.py              *** our contribution *** (LiftHammer, LiftNut, LiftSquareNut)
│   ├── env_runner/robomimic_image_runner.py  (upstream + robosuite-1.5 controller adapter)
│   ├── policy/, workspace/, model/, …    (upstream, largely untouched)
│   └── config/
│       └── task/lift_image.yaml          (upstream; the canonical config we train against)
├── scripts/
│   ├── train.sh                        canonical training (smoke / full)
│   ├── rollout_with_uncertainty.py     single-episode MP4 + JSON with per-step unc
│   ├── calibrate_threshold.py          95%-quantile threshold from N rollouts
│   ├── evaluate_ood.py                 ID vs OOD comparison plot + env smoke test
│   └── test_uncertainty.py             end-to-end estimator smoke test
├── docs/
│   ├── install.md                      the installation guide
│   ├── method.md                       how our impl deviates from paper
│   └── diffusion_policy_upstream.md    upstream Chi et al. 2023 README (preserved for reference)
├── train.py, eval.py                   upstream entry points
└── conda_environment.yaml              upstream env spec (py3.9) — see install.md for py3.11 notes
```

---

## How the method works (90 seconds)

Training is vanilla Diffusion Policy — the uncertainty estimator does **not**
touch the training loop.

At inference, for the current observation `o_t`:

1. Take the current end-effector position `p_t`.
2. Sample `N=100` points uniformly inside a 5 cm ball around `p_t`.
3. Each sampled point is paired with the current orientation and gripper
   command to form a candidate 7-D action `a^s`.
4. Evaluate `v^s = ε_θ(o_t, a^s, k=0)` once per sample — the noise network
   predicts the score at that point of action space.
5. The 100 predicted-noise vectors form a vector field `V`. Fit GMMs with
   1–5 modes, pick the best by BIC.
6. Return `D(V) + α·Var_g(V)` — inter-mode divergence plus weighted
   intra-mode variance.

During a rollout, the uncertainty is computed once per policy chunk (cheap) and
compared against the 95% quantile of the same metric on held-out seeds.
High uncertainty → the policy is unsure → call a human.

For the full derivation and how our implementation deviates from the paper's
`horizon=1 + abs-action` setting, see [docs/method.md](docs/method.md).

---

## Attribution

This codebase is a derivative work of
[Diffusion Policy](https://github.com/columbia-ai-robotics/diffusion_policy)
by Chi et al., 2023, released under the MIT license. We kept upstream's
`diffusion_policy/` package largely intact; our net additions are:

- `diffusion_policy/uncertainty/` (new module)
- `diffusion_policy/env/robomimic/lift_variants.py` (new OOD envs)
- Patches to `diffusion_policy/env_runner/robomimic_image_runner.py` to handle
  the robosuite 1.5 controller schema (see [docs/install.md](docs/install.md#4-robosuite-15-controller-adapter-already-in-repo))
- Everything under `scripts/` and `docs/`

The upstream README is preserved as [docs/diffusion_policy_upstream.md](docs/diffusion_policy_upstream.md).

---

## Citation

If you use this code, please cite both our paper and the underlying
Diffusion Policy work:

```bibtex
@article{he2025uncertainty,
  title   = {Uncertainty Comes for Free: Human-in-the-Loop Policies
             with Diffusion Models},
  author  = {He, Zhanpeng and Cao, Yifeng and Ciocarlie, Matei},
  journal = {arXiv preprint arXiv:2503.01876},
  year    = {2025}
}

@article{chi2023diffusionpolicy,
  title   = {Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
  author  = {Chi, Cheng and Feng, Siyuan and Du, Yilun and Xu, Zhenjia
             and Cousineau, Eric and Burchfiel, Benjamin and Song, Shuran},
  journal = {The International Journal of Robotics Research},
  year    = {2023},
  doi     = {10.1177/02783649241273668}
}
```

## License

MIT — same as upstream Diffusion Policy. See [LICENSE](LICENSE).
