# Installation

This document describes how to set up the environment for `hitl_diffusion_policy`.
The validated stack is **Python 3.11 + PyTorch 2.9 + CUDA 12.4 + robosuite 1.5 + robomimic 0.3**,
which is substantially newer than what upstream
[Diffusion Policy](https://github.com/columbia-ai-robotics/diffusion_policy) targets
(Python 3.9 + PyTorch 1.12 + robosuite 1.4 + robomimic 0.2). Because of this,
several small patches to third-party packages are required.

If you hit issues, see the [troubleshooting](#troubleshooting) section at the
bottom.

---

## 0. System requirements

- **OS**: Linux (tested on Ubuntu 22.04 inside a Docker container)
- **GPU**: NVIDIA GPU with CUDA 12.x driver (tested on A100-80GB)
- **Disk**: ~25 GB for code + conda env + one training run's checkpoints
- **Python**: 3.11
- **PyTorch**: 2.9.1+cu126

This release is **not** validated for real-robot control. The `diffusion_policy/real_world/`
directory and `demo_real_robot.py` / `eval_real_robot.py` are inherited from upstream
and preserved for reference only.

---

## 1. Install via conda

```bash
git clone https://github.com/Yifeng-Cao/hitl_DiffusionPolicy.git hitl_diffusion_policy
cd hitl_diffusion_policy

# Create the conda env. This is a modified version of the upstream DP env,
# bumped to match Python 3.11 and PyTorch 2.9.
conda env create -f conda_environment.yaml
conda activate robodiff

pip install scikit-learn   # required by the uncertainty module (GMM)
```

Then install the PyTorch3D dependency and the four shims described below.

---

## 2. PyTorch3D (built from source, CPU-only)

Upstream DP uses `pytorch3d.transforms` (rotation representations) but has no
compiled-kernel dependency. PyTorch3D does not ship a prebuilt wheel for PyTorch 2.9,
so build it from source:

```bash
# Pick any writable parent directory
cd /some/writable/dir
git clone --branch v0.7.9 https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d

# Build CPU-only (no CUDA kernels needed for our code path)
FORCE_CUDA=0 MAX_JOBS=16 \
    pip install --no-cache-dir --no-build-isolation -e .
```

The build takes ~5 minutes on a modern machine. Keep the PyTorch3D source tree
around — the install is editable.

---

## 3. Four shims for robomimic 0.3 + newer mujoco/egl

The following patches must be applied to the installed site-packages (not our
repo) because the upstream packages haven't caught up with the versions we need.

### 3.1 `mujoco_py` shim

robomimic 0.3's `env_robosuite.py` top-level imports `mujoco_py` only to reach
`mujoco_py.builder.MujocoException`. Newer `mujoco` (3.x) replaces `mujoco_py`,
but robomimic still expects the old name. Create a minimal stub:

```python
# $CONDA_PREFIX/lib/python3.11/site-packages/mujoco_py/__init__.py
from . import builder

# $CONDA_PREFIX/lib/python3.11/site-packages/mujoco_py/builder.py
class MujocoException(Exception):
    pass
```

### 3.2 `egl_probe` shim

robomimic calls `egl_probe.get_available_devices()` during `EnvRobosuite` init,
but `pip install egl_probe` requires cmake + EGL headers which frequently fails
in containers. A two-line shim is enough:

```python
# $CONDA_PREFIX/lib/python3.11/site-packages/egl_probe/__init__.py
def get_available_devices():
    import torch
    n = torch.cuda.device_count()
    return list(range(n)) if n > 0 else [0]
```

### 3.3 `robomimic.models.base_nets` lazy re-export

In robomimic 0.3, `CropRandomizer` (and friends) moved from
`robomimic.models.base_nets` to `robomimic.models.obs_core`. DP's policy code
imports from the old location. A direct `from ... import` re-export causes a
circular import, so use a module-level `__getattr__`:

```python
# Append to $CONDA_PREFIX/lib/python3.11/site-packages/robomimic/models/base_nets.py
def __getattr__(name):
    if name in ("Randomizer", "CropRandomizer", "ColorRandomizer",
                "GaussianNoiseRandomizer"):
        from robomimic.models import obs_core as _oc
        return getattr(_oc, name)
    raise AttributeError(
        f"module robomimic.models.base_nets has no attribute {name}"
    )
```

### 3.4 `imagecodecs`

Just install it — no shim needed:

```bash
pip install --no-cache-dir imagecodecs
```

---

## 4. robosuite 1.5 controller adapter (already in-repo)

robosuite 1.5 refactored its controller configuration from the flat
`OSC_POSE` dict (with `control_delta`, `damping`, `damping_limits`) into a
composite structure (`{type: BASIC, body_parts: {right: {input_type, damping_ratio, ...}}}`).

The robomimic Lift dataset was recorded with the old schema. If you feed the
old schema into robosuite 1.5 as-is, absolute actions are silently treated as
delta actions — the robot gripper goes haywire.

We have **already patched** `diffusion_policy/env_runner/robomimic_image_runner.py`
with `_adapt_legacy_controller_config` / `_translate_legacy_fields_inplace` helpers
that translate the old schema to the new one. You don't need to do anything, but
be aware:

- If you later add a new env runner (e.g. a lowdim variant), you will need to
  apply the same adapter there.
- If success rate of `lift_image_abs` training is well below the DP paper's
  number (~98%), try bumping `kp` from 150 to 300–500 in the translated
  controller config. Upstream robosuite 1.5 OSC diverges more easily than 1.4
  when the goal pose jumps sharply from rest.

---

## 5. Data

Download the robomimic Lift dataset (image observations, proficient-human
demonstrations) from the [Diffusion Policy data mirror][dp-data]:

```bash
mkdir -p data/robomimic/datasets/lift/ph
cd data/robomimic/datasets/lift/ph
wget https://diffusion-policy.cs.columbia.edu/data/training/robomimic/image/lift/ph/image.hdf5
wget https://diffusion-policy.cs.columbia.edu/data/training/robomimic/image/lift/ph/image_abs.hdf5
```

Each file is ~798 MB. Fields:

- `data/demo_*/obs/{agentview_image, robot0_eye_in_hand_image,
  robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos, ...}`
- images `(T, 84, 84, 3) uint8`
- actions `(T, 7) float64` — `xyz` + axis-angle + gripper

We recommend training with `lift_image` (delta action) rather than
`lift_image_abs` — see [method.md](method.md) for why.

[dp-data]: https://diffusion-policy.cs.columbia.edu/data/training/

---

## 6. Verify

Smoke test (trains 2 epochs on 4 parallel envs, ~5 minutes, offline wandb):

```bash
MODE=smoke bash scripts/train.sh
```

If this finishes without errors and produces a checkpoint under
`data/outputs/smoke_hitl/checkpoints/`, your install is good.

A quick uncertainty-module check (needs a trained checkpoint):

```bash
python scripts/test_uncertainty.py \
    --checkpoint path/to/checkpoint.ckpt \
    --device cuda:0
```

---

## Troubleshooting

### Training starts but rollout `test_mean_score` stays 0 and the gripper doesn't move

You are probably using `task=lift_image_abs` without the controller adapter
(§ 4). Either use `task=lift_image` (delta, validated), or make sure
`robomimic_image_runner.py` still contains the `_adapt_legacy_controller_config`
helper.

### `ModuleNotFoundError: mujoco_py` / `egl_probe` / `imagecodecs`

Apply the shims in §3.

### `ImportError: cannot import name 'CropRandomizer' from 'robomimic.models.base_nets'`

Apply the lazy re-export in §3.3.

### `pytorch3d` wheel not found / build fails

Build from source (§2). Make sure `FORCE_CUDA=0` is set — we don't need CUDA
kernels.

### Disk fills up during training

Each checkpoint is ~650 MB. With `checkpoint_every=50` over 800 epochs and
`topk.k=5`, disk usage is bounded to ~25 GB. For longer runs, watch
`data/outputs/` — old runs and wandb offline logs accumulate.

### `training.resume=True` is on by default

If you launch a new experiment whose `hydra.run.dir` collides with an existing
one, training resumes the old checkpoint. Either change `hydra.run.dir` or
pass `training.resume=False` explicitly. Our `scripts/train.sh` already sets
`training.resume=False`.
