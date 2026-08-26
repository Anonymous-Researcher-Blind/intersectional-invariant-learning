#!/usr/bin/env bash
# IIL full pipeline:
#   1. Sweep the 8x5 (lambda_irm, lambda_rex) grid at K=6/20k samples/8 epochs
#   2. Select the best combination by fairness score S
#   3. Full training with the selected hyperparameters (K=6, 15 epochs, 300k
#      samples/epoch) — train.py's own evaluate_fairness() logs a complete
#      final evaluation ("Final Run 0 — ...") at the end of this step, no
#      separate evaluation script is needed
#
# Usage:
#   bash shell/run_pipeline.sh          # GPU 0
#   bash shell/run_pipeline.sh 1        # GPU 1

set -euo pipefail

GPU="${1:-0}"
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SWEEP_DIR="$BASE_DIR/log/ai_face/sweep_v2"
SUMMARY="$SWEEP_DIR/summary.csv"

source "$BASE_DIR/fairness_env/bin/activate"
cd "$BASE_DIR"

# ============================================================
# STEP 1: Hyperparameter sweep (8x5 grid, K=6/20k samples/8 epochs)
# ============================================================
echo ""
echo "========================================================"
echo "STEP 1: Hyperparameter sweep"
echo "========================================================"
bash shell/run_sweep_v2.sh "$GPU"

# ============================================================
# STEP 2: Find optimal (lambda_irm, lambda_rex) from sweep CSV
# ============================================================
echo ""
echo "========================================================"
echo "STEP 2: Selecting best hyperparameters"
echo "========================================================"

BEST=$(python3 - <<PYEOF
import sys, pandas as pd

df = pd.read_csv("$SUMMARY")

for c in ['acc', 'fpr', 'inter_fmeo', 'skin_fmeo', 'gen_fmeo', 'age_fmeo']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df['fpr'] *= 100  # summary.csv stores fpr/acc as 0-1 fractions
df['acc'] *= 100

# Exclude collapsed models: FPR>=80% means the model predicts almost
# everything as fake (trivially equalizes group rates, not a real result).
valid = df[(df['acc'] > 60.0) & (df['fpr'] < 80.0)].copy()
if valid.empty:
    valid = df.copy()
    print("WARN: all rows would be excluded by the collapse filter, using all", file=sys.stderr)

# Fairness score S (Eq. 3): intersection and skin-tone FMEO weighted double.
valid['score'] = (2 * valid['inter_fmeo'] + 2 * valid['skin_fmeo']
                   + valid['gen_fmeo'] + valid['age_fmeo'])

best_row = valid.loc[valid['score'].idxmin()]
tag = str(best_row['model'])   # e.g. 'irm0.07_rex5.00'

import re
irm = re.search(r'irm([0-9.]+)', tag).group(1)
rex = re.search(r'rex([0-9.]+)', tag).group(1)
print(f"{irm} {rex}")
print(f"Best tag: {tag}  S={best_row['score']:.2f}  "
      f"acc={best_row['acc']:.1f}  fpr={best_row['fpr']:.1f}", file=sys.stderr)
PYEOF
)

BEST_IRM=$(echo "$BEST" | head -1 | awk '{print $1}')
BEST_REX=$(echo "$BEST" | head -1 | awk '{print $2}')
PREFIX="iil_irm${BEST_IRM}_rex${BEST_REX}"

echo "Selected: lambda_irm=$BEST_IRM  lambda_rex=$BEST_REX  prefix=$PREFIX"

# ============================================================
# STEP 3: Full training with best hyperparameters
# ============================================================
echo ""
echo "========================================================"
echo "STEP 3: Full training  (15 epochs, 300k samples/epoch)"
echo "  lambda_irm=$BEST_IRM  lambda_rex=$BEST_REX"
echo "  K=6 partitions | FPR-parity loss | balanced sampling"
echo "========================================================"

mkdir -p "log/ai_face/${PREFIX}"
python train.py \
    --prefix        "$PREFIX" \
    --lambda_irm    "$BEST_IRM" \
    --lambda_rex    "$BEST_REX" \
    --n_partitions  6 \
    --partition_steps 1 \
    --n_epoch       15 \
    --batch_size    32 \
    --lr            1e-5 \
    --max_train_samples 300000 \
    --early_stop_acc 0.0 \
    --gpu           "$GPU" \
    2>&1 | tee "log/ai_face/${PREFIX}/full_train.log"

CKPT_DIR="$BASE_DIR/log/ai_face/${PREFIX}"

echo ""
echo "========================================================"
echo "Pipeline complete."
echo "Checkpoints : $CKPT_DIR/run_0_checkpoint_epoch*.pth"
echo "Final eval  : see the last 'Final Run 0 — ...' line in"
echo "              $CKPT_DIR/full_train.log"
echo ""
echo "For an independent full-329k-image re-evaluation of a specific"
echo "checkpoint, or cross-domain (Celeb-DF/DFD/DFDC/FF++) evaluation, see:"
echo "  python reeval_epoch.py --checkpoint <ckpt.pth> --epoch_label <N>"
echo "  python eval_generalization_fairness.py --gpu $GPU"
echo "========================================================"
