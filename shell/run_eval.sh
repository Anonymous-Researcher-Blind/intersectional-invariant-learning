#!/bin/bash

source fairness_env/bin/activate

# Re-run train.py's own evaluate_fairness() on the full test set for a
# specific already-saved checkpoint, without touching a live training run.
#
# Usage: bash shell/run_eval.sh <checkpoint_path> <epoch_label> [gpu]
# Example: bash shell/run_eval.sh \
#              log/ai_face/iil_irm0.07_rex5.00/run_0_checkpoint_epoch13.pth 13

CKPT=${1:?"usage: run_eval.sh <checkpoint_path> <epoch_label> [gpu]"}
EPOCH_LABEL=${2:?"usage: run_eval.sh <checkpoint_path> <epoch_label> [gpu]"}
GPU=${3:-0}

echo "Evaluating checkpoint: $CKPT (label: $EPOCH_LABEL) on GPU $GPU"
python reeval_epoch.py \
    --checkpoint "$CKPT" \
    --epoch_label "$EPOCH_LABEL" \
    --gpu "$GPU"
