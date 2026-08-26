"""Generate all paper figures for IIL paper."""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.colors as mcolors
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

def lighten_cmap(cmap, factor=0.45):
    """Blend cmap colours with white so text stays readable in black."""
    c = cmap(np.linspace(0, 1, 256))
    c[:, :3] = c[:, :3] * (1 - factor) + factor
    return mcolors.LinearSegmentedColormap.from_list('light', c)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = _HERE  # figures output alongside this script

# ─── Published benchmark values (Table 4 of AI-Face paper, tab:paper_results) ───
PUBLISHED = {
    'Xception': {'auc': 98.583, 'fpr': 12.961, 'inter_fmeo': 10.505, 'skin_fmeo':  8.836, 'gen_fmeo': 3.975, 'age_fmeo': 27.883},
    'EffB4':    {'auc': 98.611, 'fpr': 20.066, 'inter_fmeo': 17.586, 'skin_fmeo':  8.300, 'gen_fmeo': 5.385, 'age_fmeo':  6.796},
    'ViT-B/16': {'auc': 98.690, 'fpr': 16.426, 'inter_fmeo':  9.384, 'skin_fmeo':  6.264, 'gen_fmeo': 5.104, 'age_fmeo': 14.937},
    'F3Net':    {'auc': 98.714, 'fpr': 14.679, 'inter_fmeo': 21.369, 'skin_fmeo': 19.938, 'gen_fmeo': 4.717, 'age_fmeo': 38.801},
    'SPSL':     {'auc': 98.747, 'fpr': 13.661, 'inter_fmeo': 10.379, 'skin_fmeo':  8.055, 'gen_fmeo': 4.411, 'age_fmeo': 27.614},
    'SRM':      {'auc': 97.936, 'fpr': 15.746, 'inter_fmeo': 15.142, 'skin_fmeo': 10.002, 'gen_fmeo': 6.271, 'age_fmeo': 24.843},
    'UCF':      {'auc': 98.082, 'fpr': 13.646, 'inter_fmeo': 20.134, 'skin_fmeo': 17.325, 'gen_fmeo': 5.074, 'age_fmeo': 47.500},
    'UnivFD':   {'auc': 98.192, 'fpr': 18.550, 'inter_fmeo':  6.119, 'skin_fmeo':  2.577, 'gen_fmeo': 4.503, 'age_fmeo':  5.436},
    'CORE':     {'auc': 98.579, 'fpr': 13.410, 'inter_fmeo': 15.340, 'skin_fmeo': 10.779, 'gen_fmeo': 5.795, 'age_fmeo': 33.882},
    'DAW':      {'auc': 97.811, 'fpr': 16.670, 'inter_fmeo': 16.565, 'skin_fmeo': 14.118, 'gen_fmeo': 5.510, 'age_fmeo': 45.466},
    'DAG':      {'auc': 98.771, 'fpr': 14.844, 'inter_fmeo': 12.178, 'skin_fmeo':  6.551, 'gen_fmeo': 5.910, 'age_fmeo': 15.229},
    'PG-FDD':   {'auc': 99.172, 'fpr': 10.971, 'inter_fmeo':  9.578, 'skin_fmeo':  6.465, 'gen_fmeo': 3.190, 'age_fmeo': 14.804},
}

# IIL (our method, best epoch-13 checkpoint, full training λ_IRM=0.07 λ_REx=5.0)
# All values from full acc_fairness() evaluation of epoch-13 checkpoint, matching
# Table 2 (tab:results) exactly — see full_train_irm0.07_rex5.00.log, Epoch [13/15] Eval.
# (Superseded 2026-08-19: previously epoch-11/(0.05,3.0) values, stale since the K=6
# hyperparameter sweep found (0.07,5.0) to be a real improvement — see sec:ablation.)
IIL = {'auc': 99.420, 'fpr': 2.390, 'inter_fmeo': 1.463, 'skin_fmeo': 0.730, 'gen_fmeo': 0.566, 'age_fmeo': 1.134}

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Lambda sweep heatmap (FPR + fairness score)
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(_HERE, '..', 'log', 'ai_face', 'sweep_v2', 'summary.csv'))
# sweep_v2's summary.csv has no 'find' column (train.py's own evaluate_fairness()
# doesn't compute it, unlike the old sweep's eval_benchmarks.py) and stores
# fpr/acc as raw 0-1 fractions rather than percentages (FMEO/FDP/etc columns are
# already percent-scale) — rescale so the vmin/vmax=40/100 and >=80/<=60 collapse
# thresholds below (calibrated for percentage values) still apply correctly.
for c in ['fpr', 'inter_fmeo', 'skin_fmeo', 'gen_fmeo', 'age_fmeo', 'acc']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df['fpr'] *= 100
df['acc'] *= 100

import re
df['irm'] = df['model'].apply(lambda x: float(re.search(r'irm([0-9.]+)', x).group(1)))
df['rex'] = df['model'].apply(lambda x: float(re.search(r'rex([0-9.]+)', x).group(1)))

irm_vals = sorted(df['irm'].unique())
rex_vals = sorted(df['rex'].unique())

def make_grid(col):
    grid = np.full((len(rex_vals), len(irm_vals)), np.nan)
    for _, row in df.iterrows():
        i = irm_vals.index(row['irm'])
        j = rex_vals.index(row['rex'])
        grid[j, i] = row[col]
    return grid

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))

# FPR heatmap — vmin/vmax scaled to the actual data range, not hardcoded.
# The old K=2 sweep had collapsed cells reaching FPR=100%, so a fixed
# vmin=40/vmax=100 made sense there; the K=6/20k/8ep sweep has zero
# collapses (max FPR ~23%), so a fixed 40-100 scale compresses all 40
# cells into a sliver of the colormap and renders as a single color.
fpr_grid = make_grid('fpr')
cmap_fpr = lighten_cmap(plt.cm.RdYlGn_r)
im1 = axes[0].imshow(fpr_grid, cmap=cmap_fpr,
                      vmin=np.nanmin(fpr_grid), vmax=np.nanmax(fpr_grid), aspect='auto')
axes[0].set_xticks(range(len(irm_vals)))
axes[0].set_xticklabels([f'{v:.2f}' for v in irm_vals], rotation=45, ha='right', fontsize=7)
axes[0].set_yticks(range(len(rex_vals)))
axes[0].set_yticklabels([f'{v:.0f}' for v in rex_vals], fontsize=7)
axes[0].set_xlabel(r'$\lambda_\mathrm{IRM}$', fontsize=8)
axes[0].set_ylabel(r'$\lambda_\mathrm{REx}$', fontsize=8)
axes[0].set_title('FPR (%) ↓', fontsize=8)
for j in range(len(rex_vals)):
    for i in range(len(irm_vals)):
        v = fpr_grid[j, i]
        if not np.isnan(v):
            axes[0].text(i, j, f'{v:.0f}', ha='center', va='center', fontsize=6, color='black')
plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.03)

# Fairness score heatmap
df['score'] = (2 * df['inter_fmeo'] + 2 * df['skin_fmeo']
               + df['gen_fmeo'] + df['age_fmeo'])
df.loc[(df['fpr'] >= 80) | (df['acc'] <= 60), 'score'] = np.nan
score_grid = make_grid('score')
cmap_score = lighten_cmap(plt.cm.RdYlGn_r)
cmap_score.set_bad(color='#cccccc')
im2 = axes[1].imshow(score_grid, cmap=cmap_score, vmin=50, vmax=200, aspect='auto')
axes[1].set_xticks(range(len(irm_vals)))
axes[1].set_xticklabels([f'{v:.2f}' for v in irm_vals], rotation=45, ha='right', fontsize=7)
axes[1].set_yticks(range(len(rex_vals)))
axes[1].set_yticklabels([f'{v:.0f}' for v in rex_vals], fontsize=7)
axes[1].set_xlabel(r'$\lambda_\mathrm{IRM}$', fontsize=8)
axes[1].set_ylabel(r'$\lambda_\mathrm{REx}$', fontsize=8)
axes[1].set_title('Fairness score $S$ ↓\n(grey = collapsed)', fontsize=8)
for j in range(len(rex_vals)):
    for i in range(len(irm_vals)):
        v = score_grid[j, i]
        if not np.isnan(v):
            axes[1].text(i, j, f'{v:.0f}', ha='center', va='center', fontsize=6, color='black')
        else:
            axes[1].text(i, j, 'x', ha='center', va='center', fontsize=7, color='#555555')
plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.03)

plt.tight_layout()
plt.savefig(f'{OUT}/fig_sweep_heatmap.pdf')
plt.savefig(f'{OUT}/fig_sweep_heatmap.png')
plt.close()

# Save each panel individually for subfigure use in LaTeX
for _panel_data, _fname in [
    (fpr_grid,   'fig_sweep_fpr'),
    (score_grid, 'fig_sweep_score'),
]:
    _cmaps = [lighten_cmap(plt.cm.RdYlGn_r), lighten_cmap(plt.cm.RdYlGn_r)]
    _fig2, _ax2 = plt.subplots(figsize=(3.2, 2.8))
    _is_score = 'score' in _fname
    _cmap2 = lighten_cmap(plt.cm.RdYlGn_r)
    if _is_score:
        _cmap2.set_bad(color='#cccccc')
        _vmin, _vmax = 50, 200
        _title = 'Fairness score $S$ ↓\n(grey = collapsed)'
    else:
        # Scaled to actual data range — see the matching note on the
        # combined-figure FPR heatmap above (im1) for why a fixed 40-100
        # (calibrated for the old, collapse-prone K=2 sweep) is wrong here.
        _vmin, _vmax = float(np.nanmin(_panel_data)), float(np.nanmax(_panel_data))
        _title = 'FPR (%) ↓'
    _im = _ax2.imshow(_panel_data, cmap=_cmap2, vmin=_vmin, vmax=_vmax, aspect='auto')
    _ax2.set_xticks(range(len(irm_vals)))
    _ax2.set_xticklabels([f'{v:.2f}' for v in irm_vals], rotation=45, ha='right', fontsize=7)
    _ax2.set_yticks(range(len(rex_vals)))
    _ax2.set_yticklabels([f'{v:.0f}' for v in rex_vals], fontsize=7)
    _ax2.set_xlabel(r'$\lambda_\mathrm{IRM}$', fontsize=8)
    _ax2.set_ylabel(r'$\lambda_\mathrm{REx}$', fontsize=8)
    _ax2.set_title(_title, fontsize=8)
    for _j in range(len(rex_vals)):
        for _i in range(len(irm_vals)):
            _v = _panel_data[_j, _i]
            if not np.isnan(_v):
                _ax2.text(_i, _j, f'{_v:.0f}', ha='center', va='center', fontsize=6, color='black')
            elif _is_score:
                _ax2.text(_i, _j, 'x', ha='center', va='center', fontsize=7, color='#555555')
    plt.colorbar(_im, ax=_ax2, fraction=0.046, pad=0.03)
    plt.tight_layout()
    plt.savefig(f'{OUT}/{_fname}.pdf')
    plt.savefig(f'{OUT}/{_fname}.png')
    plt.close()
print('✓ fig_sweep_heatmap')

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Training curves — baselines from published Table 4
# ─────────────────────────────────────────────────────────────────────────────
import re as re_mod

log_path = os.path.join(_HERE, '..', 'log', 'ai_face', 'iil_irm0.07_rex5.00', 'run_0.log')
epochs, fprs, aucs, inter_fmeos, skin_fmeos = [], [], [], [], []

with open(log_path) as f:
    for line in f:
        m = re_mod.search(
            r'Epoch \[(\d+)/15\] Eval.*?AUC:([\d.]+).*?FPR:([\d.]+)'
            r'.*?inter FMEO:([\d.]+).*?skin FMEO:([\d.]+)', line)
        if m and 'INFO' not in line:
            epochs.append(int(m.group(1)))
            aucs.append(float(m.group(2)) * 100)
            fprs.append(float(m.group(3)) * 100)
            inter_fmeos.append(float(m.group(4)))
            skin_fmeos.append(float(m.group(5)))

BEST_EP = 13  # best fairness-score epoch (S=6.09; see sec:ablation "Checkpoint selection")

# ── colour palette (no duplicates) ───────────────────────────────────────────
_C_IIL      = '#d62728'   # IIL main line (FPR, inter-FMEO, AUC)
_C_IIL_SKIN = '#e88080'   # IIL skin-FMEO — lighter red, same hue
_C_BEST     = '#f5b8b8'   # best-ckpt star — lightest shade, same hue
_C_EFFB4    = '#ff7f0e'   # EffB4 baseline
_C_DAG      = '#2ca02c'   # DAG baseline
_C_PGFDD    = '#9467bd'   # PG-FDD baseline

_curve_fs = 13   # axis labels / tick labels
_leg_fs   = 12   # legend

fig, axes = plt.subplots(1, 3, figsize=(12.5, 2.8))
plt.subplots_adjust(right=0.78, wspace=0.55)

# ── FPR ──────────────────────────────────────────────────────────────────────
axes[0].plot(epochs, fprs, 'o-', color=_C_IIL, lw=1.5, ms=4)
axes[0].axhline(PUBLISHED['EffB4']['fpr'],  ls='--', color=_C_EFFB4, lw=1)
axes[0].axhline(PUBLISHED['DAG']['fpr'],    ls='--', color=_C_DAG,   lw=1)
axes[0].axhline(PUBLISHED['PG-FDD']['fpr'], ls='--', color=_C_PGFDD, lw=1)
if BEST_EP in epochs:
    _idx = epochs.index(BEST_EP)
    axes[0].scatter([epochs[_idx]], [fprs[_idx]], marker='*', s=160,
                    color=_C_BEST, edgecolors=_C_IIL, linewidths=0.8, zorder=5)
axes[0].set_xlabel('Epoch', fontsize=_curve_fs)
axes[0].set_ylabel('FPR (%)', fontsize=_curve_fs)
axes[0].set_title('FPR ↓', fontsize=_curve_fs+1)
axes[0].tick_params(labelsize=_curve_fs-1)
axes[0].set_ylim(0, 25)
axes[0].grid(True, alpha=0.3)

# ── FMEO ─────────────────────────────────────────────────────────────────────
axes[1].plot(epochs, inter_fmeos, 'o-',  color=_C_IIL,      lw=1.5, ms=4)
axes[1].plot(epochs, skin_fmeos,  's--', color=_C_IIL_SKIN,  lw=1.2, ms=3)
axes[1].axhline(PUBLISHED['EffB4']['inter_fmeo'],  ls='--', color=_C_EFFB4, lw=1)
axes[1].axhline(PUBLISHED['DAG']['inter_fmeo'],    ls='--', color=_C_DAG,   lw=1)
axes[1].axhline(PUBLISHED['PG-FDD']['inter_fmeo'], ls='--', color=_C_PGFDD, lw=1)
if BEST_EP in epochs:
    _idx = epochs.index(BEST_EP)
    axes[1].scatter([epochs[_idx]], [inter_fmeos[_idx]], marker='*', s=160,
                    color=_C_BEST, edgecolors=_C_IIL, linewidths=0.8, zorder=5)
axes[1].set_xlabel('Epoch', fontsize=_curve_fs)
axes[1].set_ylabel('FMEO (%)', fontsize=_curve_fs)
axes[1].set_title('Inter-FMEO ↓', fontsize=_curve_fs+1)
axes[1].tick_params(labelsize=_curve_fs-1)
axes[1].set_ylim(0, 20)
axes[1].grid(True, alpha=0.3)

# ── AUC ──────────────────────────────────────────────────────────────────────
axes[2].plot(epochs, aucs, 'o-', color=_C_IIL, lw=1.5, ms=4)
axes[2].axhline(PUBLISHED['EffB4']['auc'],  ls='--', color=_C_EFFB4, lw=1)
axes[2].axhline(PUBLISHED['DAG']['auc'],    ls='--', color=_C_DAG,   lw=1)
axes[2].axhline(PUBLISHED['PG-FDD']['auc'], ls='--', color=_C_PGFDD, lw=1)
if BEST_EP in epochs:
    _idx = epochs.index(BEST_EP)
    axes[2].scatter([epochs[_idx]], [aucs[_idx]], marker='*', s=160,
                    color=_C_BEST, edgecolors=_C_IIL, linewidths=0.8, zorder=5)
axes[2].set_xlabel('Epoch', fontsize=_curve_fs)
axes[2].set_ylabel('AUC (%)', fontsize=_curve_fs)
axes[2].set_title('AUC ↑', fontsize=_curve_fs+1)
axes[2].tick_params(labelsize=_curve_fs-1)
axes[2].set_ylim(98, 100)
axes[2].grid(True, alpha=0.3)

# ── Single shared legend below all three panels ───────────────────────────────
from matplotlib.lines import Line2D as _L2D
_leg_handles = [
    _L2D([0],[0], color=_C_IIL,      lw=1.5, marker='o', ms=4, label='IIL (ours) — FPR / AUC'),
    _L2D([0],[0], color=_C_IIL_SKIN, lw=1.2, marker='s', ms=3, ls='--', label='IIL (ours) — Skin FMEO'),
    _L2D([0],[0], color=_C_EFFB4,    lw=1,   ls='--',    label='EffB4'),
    _L2D([0],[0], color=_C_DAG,      lw=1,   ls='--',    label='DAG'),
    _L2D([0],[0], color=_C_PGFDD,    lw=1,   ls='--',    label='PG-FDD'),
    _L2D([0],[0], marker='*', color='w', markerfacecolor=_C_BEST,
         markeredgecolor=_C_IIL, markeredgewidth=0.8, ms=9, label='Best ckpt'),
]
fig.legend(handles=_leg_handles,
           loc='upper left', bbox_to_anchor=(0.80, 0.98),
           ncol=1, fontsize=_leg_fs, frameon=True, borderaxespad=0,
           handletextpad=0.5, labelspacing=0.7, markerscale=1.4)

plt.savefig(f'{OUT}/fig_training_curves.pdf')
plt.savefig(f'{OUT}/fig_training_curves.png')
plt.close()
print('✓ fig_training_curves')

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: Fairness–utility scatter — all baselines from published Table 4
# ─────────────────────────────────────────────────────────────────────────────
# Per-model mild color + marker so legend identifies each point
_model_style = {
    'Xception': ('#4e79a7', 'o'),
    'EffB4':    ('#f28e2b', 's'),
    'ViT-B/16': ('#59a14f', 'D'),
    'F3Net':    ('#e15759', '^'),
    'SPSL':     ('#76b7b2', 'v'),
    'SRM':      ('#edc948', '<'),
    'UCF':      ('#b07aa1', '>'),
    'UnivFD':   ('#ff9da7', 'p'),
    'CORE':     ('#9c755f', 'h'),
    'DAW':      ('#bab0ac', 'P'),
    'DAG':      ('#86bcb6', 'X'),
    'PG-FDD':   ('#c5b0d5', '*'),
}

fig, ax = plt.subplots(figsize=(2.6, 2.6))

legend_handles = []
for name, d in PUBLISHED.items():
    color, marker = _model_style[name]
    ax.scatter(d['auc'], d['inter_fmeo'], c=color, s=40, zorder=2,
               marker=marker, edgecolors='white', linewidths=0.3)
    legend_handles.append(
        plt.Line2D([0], [0], marker=marker, color='w', markerfacecolor=color,
                   markersize=6, label=name, markeredgewidth=0.3,
                   markeredgecolor='grey')
    )

ax.scatter(IIL['auc'], IIL['inter_fmeo'], c='#d62728', s=150,
           marker='*', zorder=5, edgecolors='darkred', linewidths=0.5)
legend_handles.append(
    plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='#d62728',
               markersize=9, label='IIL (ours)', markeredgewidth=0.5,
               markeredgecolor='darkred')
)

ax.set_xlabel('AUC (%)  →  higher is better', fontsize=8)
ax.set_ylabel('Inter-FMEO (%)  ←  lower is better', fontsize=8)
ax.set_title('Fairness–Utility Trade-off', fontsize=9)
ax.tick_params(labelsize=7)
ax.grid(True, alpha=0.25)

ax.legend(handles=legend_handles,
          loc='upper left', bbox_to_anchor=(1.02, 1.0),
          ncol=1, fontsize=6.5, frameon=True, borderaxespad=0,
          handletextpad=0.3, labelspacing=0.4)

plt.tight_layout()
plt.savefig(f'{OUT}/fig_fairness_utility.pdf')
plt.savefig(f'{OUT}/fig_fairness_utility.png')
plt.close()
print('✓ fig_fairness_utility')

# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: Per-group FPR and TPR bar chart (IIL vs EffB4, DAG, PG-FDD)
# Per-group values extracted from acc_fairness() eval logs.
# ─────────────────────────────────────────────────────────────────────────────
groups_short = ['F-Light', 'F-Medium', 'F-Dark', 'M-Light', 'M-Medium', 'M-Dark']

effb4_fpr  = [21.995, 18.868, 33.015, 20.497, 15.438, 20.734]
effb4_tpr  = [99.638, 98.809, 97.403, 99.220, 99.252, 98.597]
dag_fpr    = [22.762, 17.142, 19.998, 18.323, 13.037, 10.578]
dag_tpr    = [99.095, 99.171, 98.544, 98.774, 99.329, 98.976]
pgfdd_fpr  = [16.880, 13.208, 11.255, 13.354, 10.896,  7.302]
pgfdd_tpr  = [98.612, 98.694, 96.102, 98.662, 99.018, 98.124]
iil_fpr    = [ 5.882,  4.877,  5.595,  6.522,  4.022,  4.501]
iil_tpr    = [98.793, 98.637, 97.115, 99.220, 98.843, 98.228]

# Vivid, diverse palette
_MILD = {
    'EffB4':      '#4c8fc0',   # medium blue
    'DAG':        '#3faa72',   # medium green
    'PG-FDD':     '#9b6fc4',   # medium purple
    'IIL (ours)': '#e07c3a',   # medium orange
}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.2))
plt.subplots_adjust(right=0.78)

x = np.arange(len(groups_short)) * 1.2
w = 0.25

for ax_idx, (bars_data, ylabel, title, ylim, model_order) in enumerate([
    (
        [effb4_fpr, dag_fpr, pgfdd_fpr, iil_fpr],
        'FPR (%)', 'False Positive Rate per Group ↓', (0, 40),
        ['EffB4', 'DAG', 'PG-FDD', 'IIL (ours)'],
    ),
    (
        [effb4_tpr, dag_tpr, pgfdd_tpr, iil_tpr],
        'TPR (%)', 'True Positive Rate per Group ↑', (90, 100),
        ['EffB4', 'DAG', 'PG-FDD', 'IIL (ours)'],
    ),
]):
    offsets = [-1.5*w, -0.5*w, 0.5*w, 1.5*w]
    for data, off, lbl in zip(bars_data, offsets, model_order):
        col = _MILD[lbl]
        axes[ax_idx].bar(x + off, data, w, label=lbl, color=col,
                         alpha=0.88, zorder=3, edgecolor='white', linewidth=0.4)
    axes[ax_idx].set_xticks(x)
    axes[ax_idx].set_xticklabels(groups_short, fontsize=8, rotation=30, ha='right')
    axes[ax_idx].set_ylabel(ylabel, fontsize=9)
    axes[ax_idx].set_title(title, fontsize=9)
    axes[ax_idx].set_ylim(*ylim)
    axes[ax_idx].grid(True, alpha=0.3, axis='y', zorder=0)

# Vertical legend in right margin
_handles, _labels = axes[0].get_legend_handles_labels()
fig.legend(_handles, _labels,
           loc='upper left', bbox_to_anchor=(0.80, 0.98),
           ncol=1, fontsize=10, frameon=True, borderaxespad=0,
           handletextpad=0.5, labelspacing=0.7)

plt.savefig(f'{OUT}/fig_per_group_rates.pdf')
plt.savefig(f'{OUT}/fig_per_group_rates.png')
plt.close()
print('✓ fig_per_group_rates')

# ─────────────────────────────────────────────────────────────────────────────
# Figure 5: Radar chart — Xception/EffB4 from published Table 4
# ─────────────────────────────────────────────────────────────────────────────
metrics_labels = ['Inter\nFMEO', 'Skin\nFMEO', 'Gen\nFMEO', 'Age\nFMEO', 'FPR', 'AUC\n(inv)']

effb4_raw = [
    PUBLISHED['EffB4']['inter_fmeo'], PUBLISHED['EffB4']['skin_fmeo'],
    PUBLISHED['EffB4']['gen_fmeo'],   PUBLISHED['EffB4']['age_fmeo'],
    PUBLISHED['EffB4']['fpr'],        PUBLISHED['EffB4']['auc'],
]
dag_raw = [
    PUBLISHED['DAG']['inter_fmeo'], PUBLISHED['DAG']['skin_fmeo'],
    PUBLISHED['DAG']['gen_fmeo'],   PUBLISHED['DAG']['age_fmeo'],
    PUBLISHED['DAG']['fpr'],        PUBLISHED['DAG']['auc'],
]
pgfdd_raw = [
    PUBLISHED['PG-FDD']['inter_fmeo'], PUBLISHED['PG-FDD']['skin_fmeo'],
    PUBLISHED['PG-FDD']['gen_fmeo'],   PUBLISHED['PG-FDD']['age_fmeo'],
    PUBLISHED['PG-FDD']['fpr'],        PUBLISHED['PG-FDD']['auc'],
]
iil_raw = [
    IIL['inter_fmeo'], IIL['skin_fmeo'],
    IIL['gen_fmeo'],   IIL['age_fmeo'],
    IIL['fpr'],        IIL['auc'],
]

worst = [max(effb4_raw[i], dag_raw[i], pgfdd_raw[i], iil_raw[i]) for i in range(len(metrics_labels))]
best  = [min(effb4_raw[i], dag_raw[i], pgfdd_raw[i], iil_raw[i]) for i in range(len(metrics_labels))]

def norm(vals):
    return [(worst[i] - vals[i]) / (worst[i] - best[i] + 1e-9) for i in range(len(vals))]

eff_n   = norm(effb4_raw)
dag_n   = norm(dag_raw)
pgfdd_n = norm(pgfdd_raw)
iil_n   = norm(iil_raw)

N = len(metrics_labels)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]
for data in [eff_n, dag_n, pgfdd_n, iil_n]:
    data.append(data[0])

fig, ax = plt.subplots(figsize=(3.8, 3.6), subplot_kw=dict(polar=True))

ax.plot(angles, eff_n,   's--', lw=1.5, color='#ff7f0e', label='EffB4',     ms=4)
ax.fill(angles, eff_n,   alpha=0.08, color='#ff7f0e')
ax.plot(angles, dag_n,   '^--', lw=1.5, color='#2ca02c', label='DAG',       ms=4)
ax.fill(angles, dag_n,   alpha=0.08, color='#2ca02c')
ax.plot(angles, pgfdd_n, 'v--', lw=1.5, color='#9467bd', label='PG-FDD',    ms=4)
ax.fill(angles, pgfdd_n, alpha=0.08, color='#9467bd')
ax.plot(angles, iil_n,   'D-',  lw=2,   color='#d62728', label='IIL (ours)', ms=5)
ax.fill(angles, iil_n,   alpha=0.15, color='#d62728')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics_labels, size=7.5)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['', '', '', ''], size=6)
ax.set_title('Fairness & Utility Profile\n(outer = better)', pad=12, size=9)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10),
          ncol=4, fontsize=7.5, frameon=True, borderaxespad=0)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUT}/fig_radar.pdf')
plt.savefig(f'{OUT}/fig_radar.png')
plt.close()
print('✓ fig_radar')

print('\nAll figures saved to', OUT)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 6: UMAP comparison — EffB4, DAG, PG-FDD, IIL (2×2 grid)
# Each panel: scatter colored by Real/Fake showing separation quality.
# Loads /tmp/umap_data_<model>.npz produced by gen_umap_attn.py
# ─────────────────────────────────────────────────────────────────────────────
_umap_models = [
    ('efficientnet',     'EffB4'),
    ('dag_fdd',          'DAG'),
    ('fair_df_detector', 'PG-FDD'),
    ('iil',              'IIL (ours)'),
]
_umap_paths = {name: f'/tmp/umap_data_{name}.npz' for name, _ in _umap_models}

if all(os.path.exists(p) for p in _umap_paths.values()):
    import umap as umap_lib

    _group_names  = ['F-Light', 'F-Medium', 'F-Dark', 'M-Light', 'M-Medium', 'M-Dark']
    _group_colors = ['#1f77b4', '#aec7e8', '#17becf',
                     '#d62728', '#ff9896', '#e377c2']
    _label_colors = {0: '#2ca02c', 1: '#d62728'}
    _label_names  = {0: 'Real', 1: 'Fake'}
    _model_border = {
        'efficientnet': '#ff7f0e', 'dag_fdd': '#2ca02c',
        'fair_df_detector': '#9467bd', 'iil': '#d62728',
    }

    # Smaller panels; extra right margin reserved for the two row legends
    fig, axes = plt.subplots(2, 4, figsize=(7.5, 3.8))
    plt.subplots_adjust(left=0.04, right=0.80, top=0.91, bottom=0.03,
                        hspace=0.18, wspace=0.08)

    for col, (name, dname) in enumerate(_umap_models):
        _d   = np.load(_umap_paths[name])
        _f   = _d['feats'].astype(np.float32)
        _lbl = _d['labels'].astype(int)
        _grp = _d['groups'].astype(int)

        print(f'  UMAP {dname}…', flush=True)
        reducer = umap_lib.UMAP(n_components=2, n_neighbors=30, min_dist=0.1,
                                metric='cosine', random_state=42, verbose=False)
        emb = reducer.fit_transform(_f)

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        # Top row: colored by Real/Fake — no in-plot legend
        for lbl, col_c in _label_colors.items():
            mask = _lbl == lbl
            ax_top.scatter(emb[mask, 0], emb[mask, 1],
                           c=col_c, s=1.5, alpha=0.30, linewidths=0,
                           rasterized=True)
        ax_top.set_title(dname, fontsize=8, fontweight='bold',
                         color=_model_border[name], pad=2)
        ax_top.tick_params(labelleft=False, labelbottom=False,
                           left=False, bottom=False)
        ax_top.set_aspect('equal', 'datalim')
        ax_top.grid(False)
        if col == 0:
            ax_top.set_ylabel('Real / Fake', fontsize=7)

        # Bottom row: colored by intersectional group — no in-plot legend
        for g, (gname, gcol) in enumerate(zip(_group_names, _group_colors)):
            mask = _grp == g
            ax_bot.scatter(emb[mask, 0], emb[mask, 1],
                           c=gcol, s=1.5, alpha=0.35, linewidths=0,
                           rasterized=True)
        ax_bot.tick_params(labelleft=False, labelbottom=False,
                           left=False, bottom=False)
        ax_bot.set_aspect('equal', 'datalim')
        ax_bot.grid(False)
        if col == 0:
            ax_bot.set_ylabel('Demographic\nGroup', fontsize=7)

    # ── Shared legends placed in the right margin, outside all subplots ───────
    from matplotlib.lines import Line2D as _L2D
    _leg_top_handles = [
        _L2D([0], [0], marker='o', color='w', markerfacecolor=c,
             markersize=5, label=n)
        for n, c in [('Real', _label_colors[0]), ('Fake', _label_colors[1])]
    ]
    _leg_bot_handles = [
        _L2D([0], [0], marker='o', color='w', markerfacecolor=c,
             markersize=5, label=n)
        for n, c in zip(_group_names, _group_colors)
    ]
    fig.legend(handles=_leg_top_handles,
               loc='upper left', bbox_to_anchor=(0.81, 0.97),
               fontsize=6.5, frameon=True, title='Label', title_fontsize=6.5,
               borderpad=0.5, handletextpad=0.4, labelspacing=0.4)
    fig.legend(handles=_leg_bot_handles,
               loc='upper left', bbox_to_anchor=(0.81, 0.55),
               fontsize=6.5, frameon=True, title='Group', title_fontsize=6.5,
               borderpad=0.5, handletextpad=0.4, labelspacing=0.4)

    fig.suptitle('UMAP Feature Embeddings: Real/Fake Separation & Group Structure',
                 fontsize=9, x=0.42)
    plt.savefig(f'{OUT}/fig_umap.pdf')
    plt.savefig(f'{OUT}/fig_umap.png')
    plt.close()
    print('✓ fig_umap')
else:
    _missing = [p for p in _umap_paths.values() if not os.path.exists(p)]
    print(f'⚠ fig_umap skipped — missing: {_missing}')

# ─────────────────────────────────────────────────────────────────────────────
# Figure 7: GradCAM attention maps — combined real + fake, vertical layout
# Loads /tmp/fig_attention_raw.png produced by gen_umap_attn.py
# ─────────────────────────────────────────────────────────────────────────────
import shutil as _shutil

_src = '/tmp/fig_attention_raw.png'
if os.path.exists(_src):
    _shutil.copy2(_src, f'{OUT}/fig_attention.png')
    _img = plt.imread(_src)
    _fig, _ax = plt.subplots(figsize=(_img.shape[1]/200, _img.shape[0]/200))
    _ax.imshow(_img); _ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(f'{OUT}/fig_attention.pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    print('✓ fig_attention')
else:
    print('⚠ fig_attention skipped — run gen_umap_attn.py first')

# ─────────────────────────────────────────────────────────────────────────────
# Combined figures
# ─────────────────────────────────────────────────────────────────────────────
from PIL import Image as _PILImage

def _hstack(paths, out_path):
    imgs = [_PILImage.open(p).convert('RGBA') for p in paths]
    h = max(i.height for i in imgs)
    # Scale each image to the target height, preserving aspect ratio
    def _scale(img):
        if img.height == h:
            return img
        w = round(img.width * h / img.height)
        return img.resize((w, h), _PILImage.LANCZOS)
    imgs = [_scale(i) for i in imgs]
    combined = _PILImage.new('RGBA', (sum(i.width for i in imgs), h), (255, 255, 255, 255))
    x = 0
    for img in imgs:
        combined.paste(img, (x, 0))
        x += img.width
    combined.convert('RGB').save(out_path, dpi=(200, 200))

# 1) Fairness-utility + radar — horizontal 2-panel
_fu = f'{OUT}/fig_fairness_utility.png'
_rd = f'{OUT}/fig_radar.png'
if os.path.exists(_fu) and os.path.exists(_rd):
    _out = f'{OUT}/fig_utility_radar_combined.png'
    _hstack([_fu, _rd], _out)
    _PILImage.open(_out).convert('RGB').save(
        f'{OUT}/fig_utility_radar_combined.pdf', 'PDF', resolution=200)
    print('✓ fig_utility_radar_combined')
else:
    print('⚠ fig_utility_radar_combined skipped — source PNGs missing')

# 2) Sweep heatmap — horizontal 2-panel, PDF already saved by matplotlib
print('✓ fig_sweep_heatmap (horizontal, standalone)')
