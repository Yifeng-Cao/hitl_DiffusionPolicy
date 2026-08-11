#!/bin/bash
set -e

IMAGE_NAME="diffusion_policy"
IMAGE_TAG="v1.0"

echo "Building Docker image: ${IMAGE_NAME}:${IMAGE_TAG}"
docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -f Dockerfile .
echo "Done. Image: ${IMAGE_NAME}:${IMAGE_TAG}"
