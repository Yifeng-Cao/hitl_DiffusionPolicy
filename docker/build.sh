#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

IMAGE_NAME="${1:-diffusion-policy}"
IMAGE_TAG="${2:-latest}"

echo "Building ${IMAGE_NAME}:${IMAGE_TAG} from ${REPO_ROOT}"

docker build \
    --progress=plain \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -f "${SCRIPT_DIR}/Dockerfile" \
    "${REPO_ROOT}"

echo "Done: ${IMAGE_NAME}:${IMAGE_TAG}"
