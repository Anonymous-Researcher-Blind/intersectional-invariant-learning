#!/usr/bin/env bash
# Original (round-1) lambda hyperparameter sweep over (lambda_irm, lambda_rex).
# Training : 5,000 samples, 5 epochs per combination, K=2 partitions, batch 16.
# Results  : log/ai_face/sweep/summary.csv
#
# Superseded by shell/run_sweep_v2.sh (K=6/20k samples/8 epochs, much closer
# to the deployed K=6/300k/15-epoch regime) — this smaller/faster sweep is
# kept for reference but its selection does not carry over to the deployed
# scale; see shell/run_sweep_v2.sh's header comment for why.
#
# Usage:
#   bash shell/run_sweep.sh          # GPU 0
#   bash shell/run_sweep.sh 1        # GPU 1

set -uo pipefail

GPU="${1:-0}"
IRM_GRID=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08)
REX_GRID=(1.00 2.00 3.00 4.00 5.00)

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SWEEP_DIR="$BASE_DIR/log/ai_face/sweep"
SUMMARY="$SWEEP_DIR/summary.csv"

source "$BASE_DIR/fairness_env/bin/activate"
cd "$BASE_DIR"

mkdir -p "$SWEEP_DIR"
if [ ! -f "$SUMMARY" ]; then
    echo "model,acc,auc,ap,eer,fpr,inter_fmeo,inter_fdp,inter_foae,inter_feo,skin_fmeo,skin_fdp,skin_foae,skin_feo,gen_fmeo,gen_fdp,gen_foae,gen_feo,age_fmeo,age_fdp,age_foae,age_feo,elapsed_s" > "$SUMMARY"
fi

total=$(( ${#IRM_GRID[@]} * ${#REX_GRID[@]} ))
done_n=0

for IRM in "${IRM_GRID[@]}"; do
  for REX in "${REX_GRID[@]}"; do
    done_n=$(( done_n + 1 ))
    TAG="irm${IRM}_rex${REX}"
    LOG_DIR="$SWEEP_DIR/$TAG"

    if grep -q "^${TAG}," "$SUMMARY" 2>/dev/null; then
        echo "[$done_n/$total] $TAG already in summary — skipping"
        continue
    fi

    mkdir -p "$LOG_DIR"
    echo ""
    echo "[$done_n/$total]  lambda_irm=$IRM  lambda_rex=$REX"
    echo "----------------------------------------------------"

    python train.py \
        --prefix        "sweep/$TAG" \
        --lambda_irm    "$IRM" \
        --lambda_rex    "$REX" \
        --n_partitions  2 \
        --partition_steps 1 \
        --n_epoch       5 \
        --batch_size    16 \
        --lr            1e-5 \
        --max_train_samples 5000 \
        --max_val_samples   2000 \
        --early_stop_acc 0.0 \
        --gpu           "$GPU" \
        --times         1 \
        2>&1 | tee "$LOG_DIR/train.log"

    LINE=$(grep "Final Run 0" "$LOG_DIR/train.log" | tail -1)
    if [ -z "$LINE" ]; then
        echo "  -> [ERROR] no Final Run line found for $TAG, skipping row (will retry next invocation)"
        continue
    fi

    python3 - "$TAG" "$LINE" "$SUMMARY" <<'PYEOF'
import re, sys
tag, line, summary_path = sys.argv[1], sys.argv[2], sys.argv[3]

def grab(pat, default=''):
    m = re.search(pat, line)
    return m.group(1) if m else default

row = [
    tag,
    grab(r'Acc:([\d.]+)'), grab(r'AUC:([\d.]+)'), grab(r'AP:([\d.]+)'),
    grab(r'EER:([\d.]+)'), grab(r'FPR:([\d.]+)'),
    grab(r'inter FMEO:([\d.]+)'), grab(r'inter FMEO:[\d.]+ FDP:([\d.]+)'),
    grab(r'inter FMEO:[\d.]+ FDP:[\d.]+ FOAE:([\d.]+)'),
    grab(r'inter FMEO:[\d.]+ FDP:[\d.]+ FOAE:[\d.]+ FEO:([\d.]+)'),
    grab(r'skin FMEO:([\d.]+)'), grab(r'skin FMEO:[\d.]+ FDP:([\d.]+)'),
    grab(r'skin FMEO:[\d.]+ FDP:[\d.]+ FOAE:([\d.]+)'),
    grab(r'skin FMEO:[\d.]+ FDP:[\d.]+ FOAE:[\d.]+ FEO:([\d.]+)'),
    grab(r'gen FMEO:([\d.]+)'), grab(r'gen FMEO:[\d.]+ FDP:([\d.]+)'),
    grab(r'gen FMEO:[\d.]+ FDP:[\d.]+ FOAE:([\d.]+)'),
    grab(r'gen FMEO:[\d.]+ FDP:[\d.]+ FOAE:[\d.]+ FEO:([\d.]+)'),
    grab(r'age FMEO:([\d.]+)'), grab(r'age FMEO:[\d.]+ FDP:([\d.]+)'),
    grab(r'age FMEO:[\d.]+ FDP:[\d.]+ FOAE:([\d.]+)'),
    grab(r'age FMEO:[\d.]+ FDP:[\d.]+ FOAE:[\d.]+ FEO:([\d.]+)'),
    grab(r'Time:([\d.]+)s'),
]
with open(summary_path, 'a') as f:
    f.write(','.join(row) + '\n')
print(f"  -> appended {tag} to summary.csv")
PYEOF

    rm -f "$SWEEP_DIR/$TAG/run_0_checkpoint"*.pth "$SWEEP_DIR/$TAG/run_0_checkpoint_resume.pth" 2>/dev/null

  done
done

echo ""
echo "Sweep complete ($total combinations)."
echo "Summary: $SUMMARY"
