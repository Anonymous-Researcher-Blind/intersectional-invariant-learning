#!/bin/bash

source fairness_env/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Plain BCE baseline (Table 3, Variant A): no balanced sampler, no FPR/DP
# parity loss, no IRM/REx invariance loss — a Xception model trained with
# nothing but the classification objective, for comparison against IIL's
# individual components (Variants B/C/D) and full method.

GPU="${1:-0}"
PREFIX="baseline_standard"

echo "Starting Baseline (no fairness components) training on GPU ${GPU}..."
mkdir -p "log/ai_face/${PREFIX}"
python train.py \
    --data ai_face \
    --model Xception \
    --batch_size 32 \
    --n_epoch 15 \
    --lr 1e-5 \
    --lambda_irm 0.07 \
    --lambda_rex 5.0 \
    --n_partitions 6 \
    --use_sampler False \
    --use_fpr_loss False \
    --use_irm False \
    --gpu "${GPU}" \
    --prefix "${PREFIX}" \
    2>> "log/ai_face/${PREFIX}/stderr.log"

echo "Training complete. Check log/ai_face/${PREFIX}/ for results."
