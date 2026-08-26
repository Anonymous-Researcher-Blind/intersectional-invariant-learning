# Intersectional Invariant Learning (IIL)

Anonymous code release for double-blind review (WACV 2027 submission #321).

IIL is a representation-level fairness framework for deepfake detection that
alternates between worst-case demographic partition discovery (REx) and
invariant feature learning (IRMv1), augmented with an explicit FPR-parity
objective and group-balanced sampling across six gender×skin-tone
intersectional groups.

---

## Repository layout

```
.
├── iil.py                      # IIL invariant loss primitives + IFR module
├── models.py                   # XceptionDetector (sigmoid output head)
├── train_loader.py             # AIFaceDataset loader
├── train.py                    # Training script (sweep + full training)
├── eval_generalization_fairness.py# Cross-domain (Celeb-DF/DFD/DFDC/FF++) fairness eval
├── eval_full_testsplit.py      # Full 329K-image test-split re-evaluation (all baselines + IIL)
├── reeval_epoch.py             # Re-run evaluate_fairness() on one saved checkpoint
├── requirements.txt
├── shell/
│   ├── run_sweep_v2.sh         # 8×5 hyperparameter sweep (K=6/20k samples/8 epochs — used in the paper)
│   ├── run_sweep.sh            # Original round-1 sweep (K=2/5k samples/5 epochs — superseded)
│   ├── run_pipeline.sh         # End-to-end: sweep → select → train
│   ├── run_iil.sh              # Full IIL training (selected hyperparameters)
│   ├── run_baseline.sh         # Plain BCE baseline (Table 3, Variant A)
│   └── run_eval.sh             # Re-evaluate one saved checkpoint
├── figures/                    # All paper figures (PDF)
│   ├── gen_figures.py          # Generate benchmark figures from results
│   └── gen_umap_attn.py        # Generate UMAP + GradCAM figures
├── results/
│   ├── sweep_summary.csv       # 8×5 sweep fairness scores (K=6/20k/8ep, the paper's sweep)
│   ├── generalization_fairness.txt# Cross-domain fairness (all 11 models, 4 datasets)
│   ├── generalization.txt         # Cross-domain AUC/FPR (IIL only)
│   └── training.log            # Full training log (15 epochs, selected hyperparameters)
└── checkpoints/
    └── iil_best_epoch13.pth    # IIL best checkpoint (epoch 13, S=6.09, 80 MB)
```

---

## 1. External dependencies

IIL is built on top of the **AI-Face FairnessBench** codebase, which must be
cloned alongside this repository. The AI-Face dataset and benchmark model
checkpoints must be downloaded from their official sources.

### 1a. Clone AI-Face-FairnessBench

```bash
git clone https://github.com/Purdue-M2/AI-Face-FairnessBench.git
```

Place it as a sibling directory so the layout is:

```
parent/
├── intersectional-invariant-learning/   ← this repo
└── AI-Face-FairnessBench/
```

### 1b. Download the AI-Face dataset

Images (~1.3 M faces):
> https://purdue0-my.sharepoint.com/:f:/g/personal/lin1785_purdue_edu/EoFNIgrp3A5JiIbP5fv9BqABUnbp_BnHKbvpR1xGUTaM7g

Annotations (train.csv / test.csv with demographic labels):
> https://purdue0-my.sharepoint.com/:f:/g/personal/lin1785_purdue_edu/IgA_6O457sRAR5tmhBnIRTwRARCrVHJ7TC4paxwrBszapfU

After downloading, place the images and CSVs under:

```
intersectional-invariant-learning/
└── dataset/
    ├── train.csv
    ├── test.csv
    ├── Real/
    ├── DMs/
    ├── GANs/
    └── deepfakes/
```

The CSV format follows the AI-Face benchmark (`Image Path`, `Gender`, `Age`,
`Skin Tone`, `Intersection`, `Label` columns).

### 1c. Download benchmark model checkpoints

The 10 baseline detector checkpoints (Xception, EfficientNet-B4, F3Net, SPSL,
SRM, UCF, CORE, DAW-FDD, DAG-FDD, PG-FDD) are provided by the AI-Face
benchmark. Follow their instructions:

> https://github.com/Purdue-M2/AI-Face-FairnessBench#pretrained-models

Place checkpoints under `AI-Face-FairnessBench/training/pretrained/` as
expected by the benchmark loader.

### 1d. Xception ImageNet weights (for IIL)

The IIL model (XceptionDetector) uses ImageNet-pretrained Xception weights
downloaded automatically by `pretrainedmodels` on first run. If offline,
download `xception-b5690688.pth` manually from:

> http://data.lip6.fr/cadene/pretrainedmodels/xception-b5690688.pth

and place it in `~/.cache/torch/checkpoints/`.

---

## 2. Installation

```bash
cd intersectional-invariant-learning

# Create a virtual environment (Python 3.9+ recommended)
python -m venv fairness_env
source fairness_env/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Tested on Python 3.12, PyTorch 2.1, CUDA 12.1, single NVIDIA A100 (80 GB),
128 CPU cores. The train/test `DataLoader`s use `num_workers=24`, hardcoded
in `train.py` (not a CLI flag) — on a machine with far fewer CPU cores this
will over-subscribe and the DataLoader may become I/O-bound; lower it
directly in `train.py` if so.

---

## 3. Reproduce results

### 3a. Use the pretrained IIL checkpoint

The best IIL checkpoint (epoch 13, λ_IRM=0.07, λ_REx=5.0, S=6.09) is provided
at `checkpoints/iil_best_epoch13.pth` (80 MB, tracked with Git LFS).

Run the full fairness evaluation:

```bash
# Activate environment first
source fairness_env/bin/activate

# Evaluate IIL on the AI-Face test set
python train.py \
    --prefix       iil_irm0.07_rex5.00 \
    --lambda_irm   0.07 \
    --lambda_rex   5.0 \
    --n_partitions 6 \
    --n_epoch      0 \
    --ckpt         checkpoints/iil_best_epoch13.pth \
    --gpu          0
```

Or re-evaluate this checkpoint on the full 329,309-image test split directly:

```bash
python reeval_epoch.py \
    --checkpoint checkpoints/iil_best_epoch13.pth \
    --epoch_label 13 \
    --gpu 0
```

### 3b. Full-test-split baseline re-evaluation

Re-evaluates all 10 released baseline checkpoints plus IIL on the full
329,309-image AI-Face test split, for direct comparison against the
published baseline numbers.

```bash
python eval_full_testsplit.py --gpu 0
```

### 3c. Cross-domain fairness evaluation

Evaluates all 11 models (10 benchmarks + IIL) on Celeb-DF, DFD, DFDC, FF++
demographically annotated subsets (provided in `AI-Face-FairnessBench`).

```bash
python eval_generalization_fairness.py --gpu 0
```

Results are written to `log/ai_face/<checkpoint-dir>/generalization_fairness_results.txt`.
Pre-computed results (epoch-13 checkpoint) are already included in `results/`.

---

## 4. Training from scratch

### 4a. End-to-end pipeline (sweep → train)

```bash
bash shell/run_pipeline.sh 0   # GPU 0
```

This runs:
1. 8×5 hyperparameter sweep (λ_IRM ∈ [0.01, 0.08], λ_REx ∈ {1–5}) at
   K=6, 20,000 samples/8 epochs
2. Selects the best (λ_IRM, λ_REx) by fairness score S — (0.07, 5.0) on
   our run, S=45.5
3. Full training: 15 epochs, 300K samples/epoch, K=6 partitions

train.py's own `evaluate_fairness()` logs a complete final evaluation at
the end of step 3 — no separate evaluation call is needed.

Measured on a single A100 (80 GB), 128 CPU cores: full training
took ~6.1 h total (~25 min/epoch); the 40-combination sweep took ~15.6 h
total (~23 min/combination). A full deployed-scale sweep (300K
samples/epoch × 40 combinations) would take on the order of a month, which
is why the sweep uses a reduced but still K=6-matching scale instead.

### 4b. Hyperparameter sweep only

```bash
bash shell/run_sweep_v2.sh 0
```

Trains 40 combinations for 8 epochs / 20,000 samples each at K=6 (the sweep
used in the paper). Results are written to `log/ai_face/sweep_v2/summary.csv`
(pre-computed copy already included at `results/sweep_summary.csv`).

The original, smaller round-1 sweep (`shell/run_sweep.sh`, K=2/5k
samples/5 epochs) is kept for reference but its selection does not transfer
to the deployed K=6/300k/15-epoch scale — this is exactly the gap
`run_sweep_v2.sh` was built to close (see its header comment).

### 4c. Full training with selected hyperparameters

```bash
bash shell/run_iil.sh 0
```

Trains with λ_IRM=0.07, λ_REx=5.0, K=6, 15 epochs, 300,000 samples/epoch —
the exact configuration used for every IIL result in the paper.

### 4d. Manual training invocation

```bash
python train.py \
    --prefix          iil_irm0.07_rex5.00 \
    --lambda_irm      0.07 \
    --lambda_rex      5.0 \
    --n_partitions    6 \
    --partition_steps 1 \
    --n_epoch         15 \
    --batch_size      32 \
    --lr              1e-5 \
    --max_train_samples 300000 \
    --gpu             0
```

Key arguments:

| Argument                    | Default | Description                                                     |
|------------------------------|---------|-------------------------------------------------------------------|
| `--lambda_irm`               | 0.07    | IRMv1 penalty weight (λ_IRM)                                     |
| `--lambda_rex`                | 5.0     | REx variance penalty weight (λ_REx)                              |
| `--n_partitions`             | 6       | Number of worst-case partitions K                                |
| `--partition_steps`          | 1       | Gradient steps for partition learning per batch                 |
| `--n_epoch`                  | 15      | Training epochs                                                  |
| `--batch_size`               | 32      | Batch size                                                       |
| `--lr`                       | 1e-5    | Adam learning rate                                               |
| `--max_train_samples`        | 300000  | Samples per epoch (set to -1 for full dataset)                   |
| `--gpu`                      | 0       | GPU index                                                        |
| `--prefix`                   | iil     | Output directory under `log/ai_face/<prefix>/`                  |
| `--use_sampler`               | True    | Balanced (per-intersection-group) train sampler vs. plain shuffle |
| `--use_fpr_loss`              | True    | FPR/DP parity loss term                                          |
| `--use_irm`                   | True    | IRM/REx invariance loss term (still gated to epoch>0 for the pretrain warmup) |
| `--fixed_identity_partition`  | False   | Ablation: skip learned partitioning (Step 1), use the six annotated groups directly as environments |
| `--use_feat_invariance`       | False   | Experimental: explicit representation-invariance penalty (linear-kernel MMD), not part of the submitted method |
| `--lambda_feat_mmd`           | 0.0     | Weight for `--use_feat_invariance`'s MMD penalty                 |

The `--use_sampler`/`--use_fpr_loss`/`--use_irm` flags isolate the
component-ablation variants reported in Table 3 of the paper (A: all
`False`; B: sampler only; C: sampler+FPR loss; D: all `True`, full IIL).

---

## 5. Regenerate paper figures

```bash
cd figures

# UMAP embeddings and GradCAM attention maps (run first — gen_figures.py
# loads its cached output)
python gen_umap_attn.py

# Benchmark comparison figures (scatter, radar, per-group, training curves,
# sweep heatmaps)
python gen_figures.py
```

Both scripts read from `../results/`, `../log/`, and the AI-Face benchmark
outputs. Pre-generated figures are already included in `figures/`.

---

## 6. Pre-computed results

| File | Description |
|------|-------------|
| `results/sweep_summary.csv` | 8×5 sweep (K=6/20k samples/8 epochs): all 40 (λ_IRM, λ_REx) combinations with fairness scores |
| `results/generalization_fairness.txt` | Cross-domain fairness for all 11 models across 4 datasets (Celeb-DF/DFD/DFDC/FF++) |
| `results/generalization.txt` | Cross-domain AUC/FPR for IIL |
| `results/training.log` | Full 15-epoch training log (fairness scores per epoch) |
| `checkpoints/iil_best_epoch13.pth` | Best IIL model (epoch 13, S=6.09) |

---

## 7. Git LFS

The checkpoint file (`checkpoints/iil_best_epoch13.pth`, 80 MB) is tracked
with Git LFS. After cloning, run:

```bash
git lfs pull
```

to download it. If Git LFS is not available, the checkpoint can be downloaded
from the release attachments on the repository page.

---

## License

Our code (`iil.py`, `models.py`, `train_loader.py`, `train.py`,
`eval_generalization_fairness.py`) is released under the MIT License.

The AI-Face dataset and AI-Face-FairnessBench code are subject to their own
licenses (CC BY-NC-ND 4.0 for the dataset; see the AI-Face-FairnessBench
repository for code license details). This repository does not redistribute
any AI-Face files.
