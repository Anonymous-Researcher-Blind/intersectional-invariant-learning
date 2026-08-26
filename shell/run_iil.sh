#!/bin/bash

# Full IIL training with the selected hyperparameters
# (lambda_irm=0.07, lambda_rex=5.0 — chosen by the K=6/20k-sample/8-epoch
# sweep in shell/run_sweep_v2.sh; see results/sweep_summary.csv).
#
# IFR Algorithm 1 (INV-REG, ICCV 2023) — two steps per batch:
#   Step 1 (REx):   find worst-case demographic-group partition
#   Step 2 (IRMv1): learn invariant features across that partition

source fairness_env/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPU="${1:-0}"
PREFIX="iil_irm0.07_rex5.00"

# Minimum free GPU memory (MiB) required before launching.
MEM_THRESHOLD=10000
echo "Waiting for ${MEM_THRESHOLD} MiB free on GPU ${GPU}..."
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${GPU})" -gt ${MEM_THRESHOLD} ]; do
    sleep 120
done

echo "Starting full IIL training (lambda_irm=0.07, lambda_rex=5.0, K=6) on GPU ${GPU}..."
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
    --partition_steps 1 \
    --max_train_samples 300000 \
    --gpu "${GPU}" \
    --prefix "${PREFIX}" \
    2>> "log/ai_face/${PREFIX}/stderr.log"

echo "Training complete. Evaluate with:"
echo "  bash shell/run_eval.sh ${PREFIX}"
