#!/bin/bash
# Canonical training script for HITL Diffusion Policy.
#
# This is the single source of truth for training. It supports two modes:
#   smoke: 2 epochs + rollout + checkpoint for a quick end-to-end sanity check (~5 min).
#   full:  800 epochs with periodic rollout evaluation (~12-18h on single A100).
#
# Usage:
#   bash scripts/train.sh smoke              # smoke test
#   bash scripts/train.sh full               # full training
#   MODE=full GPU=0 bash scripts/train.sh    # full on GPU 0
#   MODE=full GPU=6,7 bash scripts/train.sh  # full, GPU 6,7 visible (trains on cuda:0)
#
# Environment variables:
#   MODE                 smoke|full            (default: first CLI arg, fallback "full")
#   GPU                  CUDA_VISIBLE_DEVICES  (default: 0)
#   TASK                 hydra task name       (default: lift_image — delta action)
#   EPOCHS               training.num_epochs   (default: 800 for full, 2 for smoke)
#   BATCH_SIZE           dataloader.batch_size (default: 64)
#   WANDB_MODE           online|offline        (default: online)
#   WANDB_API_KEY        your wandb api key    (required if WANDB_MODE=online)
#   WANDB_PROJECT        wandb project name    (default: hitl-diffusion-policy)
#   RUN_NAME             run name suffix       (default: hitl)

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ---- Parse arguments ----
MODE="${1:-${MODE:-full}}"
GPU="${GPU:-0}"
TASK="${TASK:-lift_image}"
BATCH_SIZE="${BATCH_SIZE:-64}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-hitl-diffusion-policy}"
RUN_NAME="${RUN_NAME:-hitl}"

case "$MODE" in
    smoke)
        EPOCHS="${EPOCHS:-2}"
        ROLLOUT_EVERY=1
        CKPT_EVERY=1
        N_TEST=3
        MAX_STEPS=80
        N_ENVS=4
        MAX_TRAIN_STEPS=50
        MAX_VAL_STEPS=5
        RUN_DIR_NAME="smoke_${RUN_NAME}"
        WANDB_MODE="offline"
        ;;
    full)
        EPOCHS="${EPOCHS:-800}"
        ROLLOUT_EVERY=50
        CKPT_EVERY=50
        N_TEST=50
        MAX_STEPS=400
        N_ENVS=28
        MAX_TRAIN_STEPS=null
        MAX_VAL_STEPS=null
        RUN_DIR_NAME="${RUN_NAME}_${TASK}"
        ;;
    *)
        echo "Error: MODE must be 'smoke' or 'full', got '$MODE'"
        exit 1
        ;;
esac

# ---- Environment setup ----
export CUDA_VISIBLE_DEVICES="$GPU"
export WANDB_MODE="$WANDB_MODE"
if [ "$WANDB_MODE" = "online" ] && [ -n "${WANDB_API_KEY:-}" ]; then
    export WANDB_API_KEY
fi

# ---- Print configuration ----
echo "============================================================"
echo "HITL Diffusion Policy Training"
echo "============================================================"
echo "Mode:          $MODE"
echo "Task:          $TASK"
echo "Epochs:        $EPOCHS"
echo "Batch size:    $BATCH_SIZE"
echo "GPU:           $GPU"
echo "Wandb mode:    $WANDB_MODE"
echo "Wandb project: $WANDB_PROJECT"
echo "============================================================"

# ---- Run training ----
python train.py \
    --config-dir=diffusion_policy/config \
    --config-name=train_diffusion_transformer_hybrid_workspace \
    task=$TASK \
    training.num_epochs=$EPOCHS \
    training.rollout_every=$ROLLOUT_EVERY \
    training.checkpoint_every=$CKPT_EVERY \
    training.val_every=1 \
    training.device=cuda:0 \
    training.resume=False \
    training.max_train_steps=$MAX_TRAIN_STEPS \
    training.max_val_steps=$MAX_VAL_STEPS \
    dataloader.batch_size=$BATCH_SIZE \
    dataloader.num_workers=8 \
    val_dataloader.batch_size=$BATCH_SIZE \
    val_dataloader.num_workers=8 \
    task.env_runner.n_test=$N_TEST \
    task.env_runner.n_test_vis=4 \
    task.env_runner.max_steps=$MAX_STEPS \
    task.env_runner.n_envs=$N_ENVS \
    logging.project=$WANDB_PROJECT \
    logging.mode=$WANDB_MODE \
    logging.name='${now:%Y.%m.%d-%H.%M.%S}_'$RUN_NAME \
    hydra.run.dir='data/outputs/${now:%Y.%m.%d}/${now:%H.%M.%S}_'$RUN_DIR_NAME

echo ""
echo "=== Training complete ==="
