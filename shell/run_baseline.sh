#!/bin/bash

source fairness_env/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Starting Baseline (No Regularization) Training..."
mkdir -p log/ai_face/baseline_standard
python main_ifr.py \
    --data ai_face \
    --batch_size 32 \
    --n_epoch 15 \
    --lr 1e-5 \
    --lambda_irm 0.0 \
    --model Xception \
    --gpu 0 \
    --prefix baseline_standard \
    --ablation True \
    2>> log/ai_face/baseline_standard/stderr.log

echo "Training complete. Check log/ai_face/baseline_standard/ for results."
