#!/bin/bash
# Run diffusion_policy container with GPU support
# Usage: ./run.sh [extra docker args]
#   e.g. ./run.sh --name my_exp

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

IMAGE_NAME="diffusion-policy:latest"
DATA_DIR="${DATA_DIR:-/path/to/data}"

docker run \
    --gpus all \
    -it --rm \
    --shm-size=16g \
    -v "${REPO_ROOT}":/workspace/diffusion_policy \
    -v "${DATA_DIR}":/data \
    -e MUJOCO_GL=osmesa \
    -e PYOPENGL_PLATFORM=osmesa \
    "$@" \
    "${IMAGE_NAME}" \
    bash
