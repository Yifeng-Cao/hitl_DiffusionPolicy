# Diffusion Policy Docker Environment

## Overview

Built on top of the original Diffusion Policy conda environment, supporting:
- **Training**: Diffusion Policy model training
- **Sim evaluation**: LIBERO / robosuite / Push-T environments
- **Headless rendering**: MuJoCo OSMesa (suitable for servers without displays)

### Stack
- Base: `nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04`
- Python: 3.10
- PyTorch: 2.1.2 + CUDA 12.1
- MuJoCo: 2.3.7
- Robosuite: 1.4.1
- LIBERO: latest

---

## Quick Start

### 1. Build the image

```bash
cd <path-to-repo>
bash docker/build.sh
```

Build time is approximately 15-20 minutes (mostly conda environment setup).

### 2. Start the container

```bash
bash docker/run.sh
```

The container activates the `robodiff` conda environment by default, with the working directory set to `/workspace/diffusion_policy`.

### 3. Verify installation

Inside the container:

```bash
# Verify Python packages
python -c "import diffusion_policy; import libero; import robosuite; print('All imports OK')"

# Verify MuJoCo rendering
python -c "import mujoco; print('MuJoCo OK')"

# Verify GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Usage Examples

### Train on Lift task

```bash
# Download data (see docs/install.md § 5)
mkdir -p data/robomimic/datasets/lift/ph
cd data/robomimic/datasets/lift/ph
wget https://diffusion-policy.cs.columbia.edu/data/training/robomimic/image/lift/ph/image.hdf5

# Train
cd /workspace/diffusion_policy
bash scripts/train.sh smoke   # quick sanity check
bash scripts/train.sh full    # full training
```

### Evaluate a checkpoint

```bash
python eval.py \
  --checkpoint data/outputs/<run>/checkpoints/latest.ckpt \
  --output_dir data/eval_output \
  --device cuda:0
```

---

## Volume Mounts

`docker/run.sh` mounts by default:
- `<repo-root>` → `/workspace/diffusion_policy` (code)
- `$DATA_DIR` → `/data` (datasets)

To customize mount paths, set the `DATA_DIR` environment variable before running.

---

## Environment Variables

- `MUJOCO_GL=osmesa`: headless rendering mode (set by default)
- `WANDB_API_KEY`: W&B logging (optional, passed from host)

---

## Troubleshooting

### 1. MuJoCo rendering errors

Ensure `MUJOCO_GL=osmesa` is set when starting the container (`docker/run.sh` already includes this).

### 2. GPU not available

Check that the host NVIDIA driver and `nvidia-container-toolkit` are working:
```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### 3. Conda environment not activated

The container activates `robodiff` by default. If you enter manually:
```bash
conda activate robodiff
```

---

## Customization

### Adding dependencies

1. Add `pip install` commands to `docker/Dockerfile`
2. Rebuild: `bash docker/build.sh`

### Changing PyTorch version

Modify the PyTorch install step in `docker/Dockerfile` and ensure the CUDA version matches the base image.

---

## References

- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [LIBERO](https://libero-project.github.io/)
- [Robosuite](https://robosuite.ai/)
