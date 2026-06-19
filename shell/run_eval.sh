#!/bin/bash

source fairness_env/bin/activate

# Usage: bash shell/run_eval.sh <prefix> [epoch]
# Example: bash shell/run_eval.sh ifr_lambda1.0
# Example: bash shell/run_eval.sh ifr_ft_lambda1.0 5   # eval epoch 5 checkpoint

PREFIX=${1:-ifr_lambda1.0}
EPOCH=${2:-}

EPOCH_ARG=""
if [ -n "$EPOCH" ]; then
    EPOCH_ARG="--epoch $EPOCH"
fi

echo "Running evaluation for: $PREFIX ${EPOCH:+(epoch $EPOCH)}"
python eval.py \
    --prefix "$PREFIX" \
    --model Xception \
    --batch_size 16 \
    --gpu 0 \
    $EPOCH_ARG
