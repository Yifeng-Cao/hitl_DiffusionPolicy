#!/bin/bash
set -e

IMAGE_NAME="diffusion_policy"
IMAGE_TAG="v1.0"
CONTAINER_NAME="dp_train"

# Mount paths - adjust as needed
DATA_DIR="${PROJECT_ROOT:-/workspace/diffusion_policy}/data"
WORKSPACE_DIR="${PROJECT_ROOT:-/workspace/diffusion_policy}"

docker run -it --rm \
    --gpus all \
    --shm-size=16g \
    --name ${CONTAINER_NAME} \
    -v ${WORKSPACE_DIR}:/workspace/diffusion_policy \
    -v ${DATA_DIR}:/workspace/diffusion_policy/data \
    -e MUJOCO_GL=osmesa \
    -e WANDB_API_KEY=${WANDB_API_KEY:-""} \
    ${IMAGE_NAME}:${IMAGE_TAG} \
    bash
