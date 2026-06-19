#!/usr/bin/env bash
# IFR full pipeline:
#   1. Sweep 4×4 grid to find optimal (lambda_irm, lambda_rex)
#   2. Full training with best params (K=3, FPR-parity, balanced sampling)
#   3. Full eval with eval_benchmarks.py
#
# Usage (from inside ifr/):
#   bash shell/run_pipeline.sh          # GPU 0
#   bash shell/run_pipeline.sh 1        # GPU 1

set -euo pipefail

GPU="${1:-0}"
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BENCH_DIR="$(cd "$BASE_DIR/../AI-Face-FairnessBench/training" && pwd)"
SWEEP_DIR="$BASE_DIR/log/ai_face/sweep"
SUMMARY="$SWEEP_DIR/summary.csv"

source "$BASE_DIR/fairness_env/bin/activate"
cd "$BASE_DIR"

# ============================================================
# STEP 1: Hyperparameter sweep (4×4 grid around known optimum)
# ============================================================
echo ""
echo "========================================================"
echo "STEP 1: Hyperparameter sweep"
echo "========================================================"
bash shell/run_sweep.sh "$GPU"

# ============================================================
# STEP 2: Find optimal (lambda_irm, lambda_rex) from sweep CSV
# ============================================================
echo ""
echo "========================================================"
echo "STEP 2: Selecting best hyperparameters"
echo "========================================================"

BEST=$(python3 - <<'PYEOF'
import sys, pandas as pd

df = pd.read_csv('log/ai_face/sweep/summary.csv')

# Require ACC > 60% (filter degenerate collapsed solutions)
df['acc_f']  = pd.to_numeric(df['acc'],  errors='coerce')
df['fpr_f']  = pd.to_numeric(df['fpr'],  errors='coerce')
df['inter_fmeo_f'] = pd.to_numeric(df['inter_fmeo'], errors='coerce')
df['skin_fmeo_f']  = pd.to_numeric(df['skin_fmeo'],  errors='coerce')
df['gen_fmeo_f']   = pd.to_numeric(df['gen_fmeo'],   errors='coerce')
df['age_fmeo_f']   = pd.to_numeric(df['age_fmeo'],   errors='coerce')
df['find_f']       = pd.to_numeric(df['find'],        errors='coerce')

# Exclude collapsed models: FPR=100% means the model predicts everything as fake
# (trivially FMEO=0 but useless). Require FPR < 90% and ACC > 60%.
valid = df[(df['acc_f'] > 60.0) & (df['fpr_f'] < 90.0)].copy()
if valid.empty:
    valid = df[df['acc_f'] > 60.0].copy()
    print("WARN: all non-collapsed rows filtered; relaxing FPR constraint", file=sys.stderr)
if valid.empty:
    valid = df.copy()
    print("WARN: all rows below acc threshold, using all", file=sys.stderr)

# Score: weighted sum of fairness metrics (lower = better)
# Weight intersection and skin tone double — those are the problem areas
valid['score'] = (2 * valid['inter_fmeo_f']
                + 2 * valid['skin_fmeo_f']
                +     valid['gen_fmeo_f']
                +     valid['age_fmeo_f']
                + 0.5 * valid['find_f'])

best_row = valid.loc[valid['score'].idxmin()]
tag = str(best_row['model'])   # e.g. 'irm0.80_rex0.20'

import re
irm = re.search(r'irm([0-9.]+)', tag).group(1)
rex = re.search(r'rex([0-9.]+)', tag).group(1)
print(f"{irm} {rex}")
print(f"Best tag: {tag}  score={best_row['score']:.3f}  "
      f"acc={best_row['acc_f']:.1f}  "
      f"inter_fmeo={best_row['inter_fmeo_f']:.3f}  "
      f"skin_fmeo={best_row['skin_fmeo_f']:.3f}", file=sys.stderr)
PYEOF
)

# First line: "IRM REX", rest goes to stderr
BEST_IRM=$(echo "$BEST" | head -1 | awk '{print $1}')
BEST_REX=$(echo "$BEST" | head -1 | awk '{print $2}')
PREFIX="ifr_best_irm${BEST_IRM}_rex${BEST_REX}"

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

CKPT="$BASE_DIR/log/ai_face/${PREFIX}/run_0_checkpoint.pth"

# ============================================================
# STEP 4: Full evaluation with eval_benchmarks.py
# ============================================================
echo ""
echo "========================================================"
echo "STEP 4: Full evaluation"
echo "========================================================"

EVAL_CSV="$BASE_DIR/log/ai_face/${PREFIX}/eval_results.csv"

cd "$BENCH_DIR"
python eval_benchmarks.py \
    --datapath  ../../ifr/dataset/ \
    --gpu       "$GPU" \
    --model     ifr \
    --ckpt      "$CKPT" \
    --csv_out   "$EVAL_CSV" \
    2>&1 | tee "$BASE_DIR/log/ai_face/${PREFIX}/eval.log"
cd "$BASE_DIR"

echo ""
echo "========================================================"
echo "Pipeline complete."
echo "Checkpoint : $CKPT"
echo "Eval CSV   : $EVAL_CSV"
echo "Full log   : log/ai_face/${PREFIX}/"
echo "========================================================"
