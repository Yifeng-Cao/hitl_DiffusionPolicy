NAME="${CONTAINER_NAME:-dp_train}"
IMAGE="${IMAGE_NAME:-diffusion-policy:latest}"

# Set DATA_DIR and OUTPUT_DIR to your actual data/output paths on host
DATA_DIR=${DATA_DIR:-/path/to/datasets}
OUTPUT_DIR=${OUTPUT_DIR:-/path/to/output}

docker run -d --name=${NAME} \
    --userns=host \
    -v ${DATA_DIR}:/data:rw \
    -v ${OUTPUT_DIR}:/output:rw \
    --gpus=all \
    --shm-size=16g \
    $IMAGE \
    tail -f /dev/null