#!/bin/bash

# Run IFR experiments + baseline on the AI-Face deepfake detection dataset.
#
# Sweeps lambda in the range recommended by the paper (Section 5.4, Figure 6):
#   stable range: 0.02 – 0.2,  best on paper's dataset: 0.05
#
# IFR Algorithm 1 (INV-REG, ICCV 2023) — two steps per batch:
#   Step 1 (REx):   find worst-case demographic-group partition
#   Step 2 (IRMv1): learn invariant features across that partition

source fairness_env/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Minimum free GPU memory (MiB) required before launching a training run.
# Xception IFR training needs ~9 GiB; leave margin for DataLoader workers.
MEM_THRESHOLD=10000

wait_for_gpu() {
    local GPU=$1
    echo "Waiting for ${MEM_THRESHOLD} MiB free on GPU ${GPU}..."
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${GPU})" -gt ${MEM_THRESHOLD} ]; do
        FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${GPU})
        echo "  $(date +%H:%M) GPU ${GPU}: ${FREE} MiB free — waiting..."
        sleep 120
    done
    echo "  $(date +%H:%M) GPU ${GPU} ready ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${GPU}) MiB free)."
}

run_ifr() {
    local LAMBDA=$1
    local GPU=$2
    local PREFIX="ifr_lambda${LAMBDA}"
    # Skip if already fully trained (checkpoint for last epoch exists)
    if [ -f "log/ai_face/${PREFIX}/run_0_checkpoint_epoch14.pth" ]; then
        echo "Skipping ${PREFIX} — epoch 14 checkpoint already exists."
        return
    fi
    wait_for_gpu ${GPU}
    echo "Starting IFR Training (lambda_irm=${LAMBDA}, lambda_rex=0.05) on GPU ${GPU}..."
    mkdir -p log/ai_face/${PREFIX}
    python train.py \
        --data ai_face \
        --batch_size 32 \
        --n_epoch 15 \
        --lr 1e-5 \
        --lambda_irm ${LAMBDA} \
        --lambda_rex 0.05 \
        --n_partitions 2 \
        --model Xception \
        --gpu ${GPU} \
        --prefix ${PREFIX} \
        --ablation False \
        2>> log/ai_face/${PREFIX}/stderr.log
}

# Run sequentially on GPU 0.
# λ=0.05 is already running in tmux — this call will skip it once its epoch-14
# checkpoint exists, or resume from the latest checkpoint if interrupted.
run_ifr 0.02 0
run_ifr 0.05 0
run_ifr 0.1  0
run_ifr 0.2  0

echo "All IFR experiments completed. Evaluate with:"
echo "  for l in 0.02 0.05 0.1 0.2; do bash shell/run_eval.sh ifr_lambda\${l}; done"
