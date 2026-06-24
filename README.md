# Intersectional Invariant Learning (IIL)

Anonymous code release for double-blind review (WACV 2027 submission #642).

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
├── eval_generalization_fairness.py# Distribution-shift / held-out fairness eval
├── requirements.txt
├── shell/
│   ├── run_sweep.sh            # 8×5 hyperparameter sweep
│   ├── run_pipeline.sh         # End-to-end: sweep → select → train → eval
│   ├── run_iil.sh              # Full IIL training (selected hyperparameters)
│   └── run_eval.sh             # Standalone evaluation
├── figures/                    # All paper figures (PDF)
│   ├── gen_figures.py          # Generate benchmark figures from results
│   └── gen_umap_attn.py        # Generate UMAP + GradCAM figures
├── results/
│   ├── sweep_summary.csv       # 8×5 sweep fairness scores
│   ├── generalization_fairness.txt# Distribution-shift fairness (all 11 models)
│   ├── generalization.txt         # Distribution-shift AUC/FPR (IIL only)
│   └── training.log            # Full training log (15 epochs)
└── checkpoints/
    └── iil_best_epoch11.pth    # IIL best checkpoint (epoch 11, 80 MB)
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
├── Intersectional Invariant Learning/   ← this repo
└── AI-Face-FairnessBench/
```

### 1b. Download the AI-Face dataset

Images (~1.3 M faces):
> https://purdue0-my.sharepoint.com/:f:/g/personal/lin1785_purdue_edu/EoFNIgrp3A5JiIbP5fv9BqABUnbp_BnHKbvpR1xGUTaM7g

Annotations (train.csv / test.csv with demographic labels):
> https://purdue0-my.sharepoint.com/:f:/g/personal/lin1785_purdue_edu/IgA_6O457sRAR5tmhBnIRTwRARCrVHJ7TC4paxwrBszapfU

After downloading, place the images and CSVs under:

```
Intersectional Invariant Learning/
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
cd "Intersectional Invariant Learning"

# Create a virtual environment (Python 3.9+ recommended)
python -m venv fairness_env
source fairness_env/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Tested on Python 3.9, PyTorch 2.1, CUDA 12.1, single NVIDIA A100 (40 GB).

---

## 3. Reproduce results

### 3a. Use the pretrained IIL checkpoint

The best IIL checkpoint (epoch 11, λ_IRM=0.05, λ_REx=3.0) is provided at
`checkpoints/iil_best_epoch11.pth` (80 MB, tracked with Git LFS).

Run the full fairness evaluation:

```bash
# Activate environment first
source fairness_env/bin/activate

# Evaluate IIL on the AI-Face test set
python train.py \
    --prefix       iil_irm0.05_rex3.00 \
    --lambda_irm   0.05 \
    --lambda_rex   3.0 \
    --n_partitions 6 \
    --n_epoch      0 \
    --ckpt         checkpoints/iil_best_epoch11.pth \
    --gpu          0
```

### 3b. Distribution-shift / held-out fairness evaluation

Evaluates all 11 models (10 benchmarks + IIL) on Celeb-DF, DFD, DFDC, FF++
demographically annotated subsets (provided in `AI-Face-FairnessBench`).

```bash
python eval_generalization_fairness.py --gpu 0
```

Results are written to `results/generalization_fairness.txt`.
Pre-computed results are already included in `results/`.

---

## 4. Training from scratch

### 4a. End-to-end pipeline (sweep → train → eval)

```bash
bash shell/run_pipeline.sh 0   # GPU 0
```

This runs:
1. 8×5 hyperparameter sweep (λ_IRM ∈ [0.01, 0.08], λ_REx ∈ {1–5})
2. Selects (λ_IRM=0.05, λ_REx=3.0) based on fairness score S
3. Full training: 15 epochs, 300 K samples/epoch, K=6 partitions
4. Evaluation on AI-Face test set

Expected time: ~90 min/epoch on a single A100 (~22–23 h total).

### 4b. Hyperparameter sweep only

```bash
bash shell/run_sweep.sh 0
```

Trains 40 combinations for 5 epochs / 5 K samples each (~2 h total).
Results are written to `results/sweep_summary.csv`.
Pre-computed sweep results are already included.

### 4c. Full training with selected hyperparameters

```bash
bash shell/run_iil.sh 0
```

Trains with λ_IRM=0.05, λ_REx=3.0, K=6, 15 epochs.

### 4d. Manual training invocation

```
python train.py \
    --prefix          iil_irm0.05_rex3.00 \
    --lambda_irm      0.05 \
    --lambda_rex      3.0 \
    --n_partitions    6 \
    --partition_steps 1 \
    --n_epoch         15 \
    --batch_size      32 \
    --lr              1e-5 \
    --max_train_samples 300000 \
    --gpu             0
```

Key arguments:

| Argument              | Default | Description                                      |
|-----------------------|---------|--------------------------------------------------|
| `--lambda_irm`        | 0.05    | IRMv1 penalty weight (λ_IRM)                     |
| `--lambda_rex`        | 3.0     | REx variance penalty weight (λ_REx)              |
| `--n_partitions`      | 6       | Number of worst-case partitions K                |
| `--partition_steps`   | 1       | Gradient steps for partition learning per batch  |
| `--n_epoch`           | 15      | Training epochs                                  |
| `--batch_size`        | 32      | Batch size                                       |
| `--lr`                | 1e-5    | Adam learning rate                               |
| `--max_train_samples` | 300000  | Samples per epoch (set to -1 for full dataset)   |
| `--gpu`               | 0       | GPU index                                        |
| `--prefix`            | iil     | Output directory under `log/ai_face/<prefix>/`   |

---

## 5. Regenerate paper figures

```bash
cd figures

# Benchmark comparison figures (scatter, radar, per-group, training curves)
python gen_figures.py

# UMAP embeddings and GradCAM attention maps
python gen_umap_attn.py
```

Both scripts read from `../results/` and the AI-Face benchmark outputs.
Pre-generated figures are already included in `figures/`.

---

## 6. Pre-computed results

| File | Description |
|------|-------------|
| `results/sweep_summary.csv` | 8×5 sweep: all 40 (λ_IRM, λ_REx) combinations with fairness scores |
| `results/generalization_fairness.txt` | Distribution-shift fairness for all 11 models across 4 datasets |
| `results/generalization.txt` | Distribution-shift AUC/FPR for IIL |
| `results/training.log` | Full 15-epoch training log (fairness scores per epoch) |
| `checkpoints/iil_best_epoch11.pth` | Best IIL model (epoch 11, S=7.94) |

---

## 7. Git LFS

The checkpoint file (`checkpoints/iil_best_epoch11.pth`, 80 MB) is tracked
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
