#!/usr/bin/env bash
# Hyperparameter sweep v2 — reviewer YPeq's ask: original sweep was
# K=2/5 epochs/5k samples/batch16; deployed is K=6/15 epochs/300k/batch32.
# Full deployed-scale sweep over the 8x5 grid is ~37 days (infeasible: one
# full-scale run alone took 22.3h). This runs the same 40-combo grid at a
# scale much closer to deployed (K=6, matching; 20k samples/8 epochs vs
# 5k/5) — chosen to keep total runtime near ~32h while re-deriving the
# whole (lambda_irm, lambda_rex) landscape, not just re-checking the
# already-selected point.
#
# Unlike the original run_sweep.sh, this does NOT call the (nonexistent)
# eval_benchmarks.py — train.py's own evaluate_fairness() already computes
# the full FMEO/FDP/FOAE/FEO + AUC/ACC/AP/EER/FPR metrics and logs a
# "Final Run 0 — ..." line; this script just drives train.py per combo and
# parses that line.
#
# Usage: bash shell/run_sweep_v2.sh          # GPU 0
#        bash shell/run_sweep_v2.sh 1        # GPU 1

set -uo pipefail

GPU="${1:-0}"
IRM_GRID=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08)
REX_GRID=(1.00 2.00 3.00 4.00 5.00)

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SWEEP_DIR="$BASE_DIR/log/ai_face/sweep_v2"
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

    # Skip combos already completed (resumability across interruptions).
    if grep -q "^${TAG}," "$SUMMARY" 2>/dev/null; then
        echo "[$done_n/$total] $TAG already in summary — skipping"
        continue
    fi

    mkdir -p "$LOG_DIR"
    echo ""
    echo "[$done_n/$total]  lambda_irm=$IRM  lambda_rex=$REX  ($(date -u +%H:%M:%S) UTC)"
    echo "----------------------------------------------------"

    python train.py \
        --prefix        "sweep_v2/$TAG" \
        --lambda_irm    "$IRM" \
        --lambda_rex    "$REX" \
        --n_partitions  6 \
        --partition_steps 1 \
        --n_epoch       8 \
        --batch_size    32 \
        --lr            1e-5 \
        --max_train_samples 20000 \
        --max_val_samples   5000 \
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

    # Free the checkpoint — 40 combos' worth of checkpoints would be large
    # and aren't needed once the metrics are extracted.
    rm -f "$SWEEP_DIR/$TAG/run_0_checkpoint"*.pth "$SWEEP_DIR/$TAG/run_0_checkpoint_resume.pth" 2>/dev/null

  done
done

echo ""
echo "Sweep v2 complete ($total combinations)."
echo "Summary: $SUMMARY"
