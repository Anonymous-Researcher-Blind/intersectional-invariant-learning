#!/usr/bin/env bash
# Lambda hyperparameter sweep over (lambda_irm, lambda_rex).
# Training : 5 000 samples, 5 epochs per combination.
#            K=2 partitions, FPR-parity loss, group-balanced sampling.
# Evaluation: eval_benchmarks.py with acc_fairness() on 5 000 test samples.
# Results   : log/ai_face/sweep/summary.csv
#
# 2×2 corner sweep: map four extremes of (lambda_irm, lambda_rex) space to
# find which direction avoids collapse (FPR >> 20%). Then narrow from there.
#
# Usage (from inside ifr/):
#   bash shell/run_sweep.sh          # GPU 0
#   bash shell/run_sweep.sh 1        # GPU 1

set -euo pipefail

GPU="${1:-0}"
IRM_GRID=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08)
REX_GRID=(1.00 2.00 3.00 4.00 5.00)

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BENCH_DIR="$(cd "$BASE_DIR/../AI-Face-FairnessBench/training" && pwd)"
SWEEP_DIR="$BASE_DIR/log/ai_face/sweep"
SUMMARY="$SWEEP_DIR/summary.csv"

source "$BASE_DIR/fairness_env/bin/activate"
cd "$BASE_DIR"

mkdir -p "$SWEEP_DIR"
# Write header once (eval_benchmarks.py appends rows via --csv_out)
[ -f "$SUMMARY" ] && rm "$SUMMARY"

total=$(( ${#IRM_GRID[@]} * ${#REX_GRID[@]} ))
done=0

for IRM in "${IRM_GRID[@]}"; do
  for REX in "${REX_GRID[@]}"; do
    done=$(( done + 1 ))
    TAG="irm${IRM}_rex${REX}"
    LOG_DIR="$SWEEP_DIR/$TAG"
    mkdir -p "$LOG_DIR"
    CKPT="$LOG_DIR/run_0_checkpoint.pth"

    echo ""
    echo "[$done/$total]  lambda_irm=$IRM  lambda_rex=$REX"
    echo "----------------------------------------------------"

    # --- Train ---
    # batch_size=16 and n_partitions=2 keep GPU memory < 6 GiB for the sweep;
    # full training uses batch_size=32 and n_partitions=3.
    python train.py \
        --prefix    "sweep/$TAG" \
        --lambda_irm "$IRM" \
        --lambda_rex  "$REX" \
        --n_epoch 5 \
        --batch_size 16 \
        --n_partitions 2 \
        --partition_steps 1 \
        --max_train_samples 5000 \
        --max_val_samples   2000 \
        --early_stop_acc 0.0 \
        --gpu "$GPU" \
        2>&1 | tee "$LOG_DIR/train.log"

    # --- Eval ---
    cd "$BENCH_DIR"
    python eval_benchmarks.py \
        --datapath ../../ifr/dataset/ \
        --gpu "$GPU" \
        --model ifr \
        --ckpt "$CKPT" \
        --max_samples 5000 \
        --csv_out "$SUMMARY" \
        2>&1 | tee "$LOG_DIR/eval.log"
    cd "$BASE_DIR"

    # Rename 'model' column value to the combo tag in the last CSV row
    # (sed in-place: replace the model name 'ifr' with the tag on the last line)
    sed -i "$ s/^ifr,/$TAG,/" "$SUMMARY"

    # Quick progress peek
    FIND=$(grep -oP 'FIND \(individual fairness\): \K[0-9.]+' "$LOG_DIR/eval.log" || echo "?")
    FMEO=$(grep -oP 'inter_F_meo[^:]*:([\d.]+)' "$LOG_DIR/eval.log" | grep -oP '[\d.]+$' || echo "?")
    echo "  -> FIND=$FIND%  inter_FMEO=$FMEO%"
  done
done

echo ""
echo "Sweep complete ($total combinations)."
echo "Summary: $SUMMARY"
