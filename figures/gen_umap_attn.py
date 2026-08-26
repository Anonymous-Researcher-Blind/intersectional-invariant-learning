"""
Pre-compute feature embeddings (UMAP) and GradCAM attention maps.

UMAP: 4 models: EffB4, DAG, PG-FDD, IIL (epoch 13, best checkpoint).
Attention: all 4 models, one real + one fake image per gender x skin-tone
group (6 groups), GradCAM backprop from the true-class score for each.

Saves:
  /tmp/umap_data_<model>.npz    — one file per model for UMAP
  /tmp/fig_attention_raw.png    — attention grid: 6 groups x real+fake, all 4 models

Usage:
  cd figures
  python gen_umap_attn.py [--gpu 0] [--max_per_cell 400]
"""

import sys, os, argparse
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tv_transforms
import pandas as pd
import cv2

# ── paths ─────────────────────────────────────────────────────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))
IIL_DIR   = os.path.abspath(os.path.join(_HERE, '..'))
BENCH_DIR = os.path.abspath(os.path.join(_HERE, '..', '..', 'AI-Face-FairnessBench', 'training'))
DATA_DIR  = os.path.join(IIL_DIR, 'dataset')
PRETRAINED = os.path.join(BENCH_DIR, 'pretrained')

# IIL_DIR must precede BENCH_DIR so 'models' resolves to ifr/models.py
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, IIL_DIR)

parser = argparse.ArgumentParser()
parser.add_argument('--gpu',          type=int, default=0)
parser.add_argument('--max_per_cell', type=int, default=400)
args = parser.parse_args()

DEVICE = torch.device(f'cuda:{args.gpu}')

# ── benchmark model setup (must happen before any DETECTOR import) ────────────
import numpy as _np_bk
_orig_load = torch.load
def _patched_load(path, *a, **kw):
    if 'xception-b5690688' in str(path) and not os.path.exists(path):
        return {'conv1.weight': torch.zeros(32, 3, 3, 3)}
    return _orig_load(path, *a, **kw)
torch.load = _patched_load

import loss.bal_loss as _bal_mod
def _ldam_init(self, cls_num_list, max_m=0.5, weight=None, s=30):
    super(_bal_mod.LDAMLoss, self).__init__()
    self.device = DEVICE
    m_list = 1.0 / _np_bk.sqrt(_np_bk.sqrt(cls_num_list))
    m_list = m_list * (max_m / _np_bk.max(m_list))
    m_list = torch.FloatTensor(m_list).to(self.device)
    self.m_list = m_list
    assert s > 0; self.s = s; self.weight = weight
_bal_mod.LDAMLoss.__init__ = _ldam_init

from detectors import DETECTOR
from transform import get_albumentations_transforms

# ── constants ─────────────────────────────────────────────────────────────────
PATH_REMAP = {
    'DMs/CommercialTools':              'DMs/CommercialTools_CelebAHQ_processed',
    'DMs/latent_diffusion':             'DMs/latent_diffusion_FFHQ',
    'DMs/Palette':                      'DMs/Palette_CelebAHQ',
    'DMs/StableDiffusion1.5':           'DMs/StableDiffusion1.5_wiki_processed_process',
    'DMs/StableDiffusion_Inpainting':   'DMs/StableDiffusion_Inpainting_wiki_processed_process',
    'GANs/MMD_GAN':                     'GANs/MMD_GAN_CelebA',
    'GANs/STGAN':                       'GANs/STGAN_CelebA',
    'GANs/stylegan3':                   'GANs/stylegan3_T_FFHQU_processed',
    'GANs/StyleGAN2':                   'GANs/StyleGAN2_FFHQ',
    'GANs/taming_transformer_VQGAN':    'GANs/taming_transformer:VQGAN',
}

BENCH_TRANSFORMS = get_albumentations_transforms([''])

IIL_TRANSFORMS = tv_transforms.Compose([
    tv_transforms.Resize((299, 299)),
    tv_transforms.ToTensor(),
    tv_transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

GROUP_NAMES = ['F-Light', 'F-Medium', 'F-Dark', 'M-Light', 'M-Medium', 'M-Dark']

_IIL_CKPT_DIR = os.path.join(IIL_DIR, 'log/ai_face/iil_irm0.07_rex5.00')

MODEL_CFG = {
    # ── UMAP models (4 baselines + IIL ep13, new best checkpoint) ─────────
    'efficientnet':     {
        'ckpt':          os.path.join(PRETRAINED, 'efficientnet.pth'),
        'feat_hook_path': 'backbone.last_layer',
        'cam_hook_path':  'backbone.efficientnet._blocks',
        'is_iil':        False,
    },
    'dag_fdd':          {
        'ckpt':          os.path.join(PRETRAINED, 'dag_fdd.pth'),
        'feat_hook_path': 'backbone.last_linear',
        'cam_hook_path':  'backbone.conv4.pointwise',
        'is_iil':        False,
    },
    'fair_df_detector': {
        'ckpt':          os.path.join(PRETRAINED, 'pg_fdd.pth'),
        'feat_hook_path': 'head_fused.mlp.2',
        'cam_hook_path':  'encoder_f.conv4.pointwise',
        'is_iil':        False,
    },
    'iil':              {
        'ckpt':          os.path.join(_IIL_CKPT_DIR, 'run_0_checkpoint_epoch13.pth'),
        'feat_hook_path': 'model.last_linear',
        'cam_hook_path':  'model.conv4.pointwise',
        'is_iil':        True,
    },
    # ── Attention-only: IIL at epochs 1, 7, 13 (early / mid / new best) ───
    'iil_ep1':          {
        'ckpt':          os.path.join(_IIL_CKPT_DIR, 'run_0_checkpoint_epoch1.pth'),
        'feat_hook_path': 'model.last_linear',
        'cam_hook_path':  'model.conv4.pointwise',
        'is_iil':        True,
    },
    'iil_ep7':          {
        'ckpt':          os.path.join(_IIL_CKPT_DIR, 'run_0_checkpoint_epoch7.pth'),
        'feat_hook_path': 'model.last_linear',
        'cam_hook_path':  'model.conv4.pointwise',
        'is_iil':        True,
    },
    'iil_ep13':         {
        'ckpt':          os.path.join(_IIL_CKPT_DIR, 'run_0_checkpoint_epoch13.pth'),
        'feat_hook_path': 'model.last_linear',
        'cam_hook_path':  'model.conv4.pointwise',
        'is_iil':        True,
    },
}
DISPLAY_NAMES = {
    'efficientnet': 'EffB4', 'dag_fdd': 'DAG',
    'fair_df_detector': 'PG-FDD', 'iil': 'IIL (ours)',
    'iil_ep1': 'IIL Ep 1', 'iil_ep7': 'IIL Ep 7', 'iil_ep13': 'IIL Ep 13\n(best)',
}


def resolve_path(rel):
    rel = rel.replace('/AI_Face_imagesV2/', '')
    for pfx, disk in PATH_REMAP.items():
        if rel.startswith(pfx):
            rel = disk + rel[len(pfx):]
            break
    return os.path.join(DATA_DIR, rel)


def get_attr(obj, dotpath):
    for part in dotpath.split('.'):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_benchmark_model(name, cfg):
    model = DETECTOR[name]().to(DEVICE)
    state = torch.load(cfg['ckpt'], map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    model_sd = model.state_dict()
    state = {k: v for k, v in state.items()
             if k not in model_sd or v.shape == model_sd[k].shape}
    model.load_state_dict(state, strict=False)
    return model


def load_iil_model(cfg):
    from models import XceptionDetector
    model = XceptionDetector(num_classes=1).to(DEVICE)
    state = torch.load(cfg['ckpt'], map_location=DEVICE, weights_only=False)
    state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state)
    return model


def load_model(name, cfg):
    if cfg['is_iil']:
        model = load_iil_model(cfg)
    else:
        model = load_benchmark_model(name, cfg)
    model.eval()
    print(f'  Loaded {DISPLAY_NAMES[name]}')
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────────────────────────────────────

class StratifiedSubset(Dataset):
    """Up to max_per_cell images per (group, label) cell."""
    def __init__(self, csv_path, max_per_cell, is_iil):
        df = pd.read_csv(csv_path)
        kept = []
        for g in range(6):
            for lbl in [0, 1]:
                sub = df[(df['Intersection'] == g) & (df['Target'] == lbl)]
                if len(sub) > max_per_cell:
                    sub = sub.sample(max_per_cell, random_state=42)
                kept.append(sub)
        self.df = pd.concat(kept).reset_index(drop=True)
        self.is_iil = is_iil
        print(f'  Stratified subset: {len(self.df)} images')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = resolve_path(row['Image Path'])
        try:
            pil = Image.open(path).convert('RGB')
        except Exception:
            pil = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        if self.is_iil:
            tensor = IIL_TRANSFORMS(pil)
        else:
            arr = np.array(pil)
            tensor = BENCH_TRANSFORMS(image=arr)['image']
        return tensor, int(row['Target']), int(row['Intersection'])


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction (UMAP)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features(model_name, model, cfg, csv_path, max_per_cell):
    dataset = StratifiedSubset(csv_path, max_per_cell, cfg['is_iil'])
    loader = DataLoader(dataset, batch_size=64, num_workers=4,
                        pin_memory=True, shuffle=False)

    # Register pre-hook on the final linear layer
    feat_buf = []
    hook_target = get_attr(model, cfg['feat_hook_path'])
    hook = hook_target.register_forward_pre_hook(
        lambda m, inp: feat_buf.append(inp[0].detach().cpu()))

    feats, labels, groups = [], [], []
    for i, (imgs, lbl, grp) in enumerate(loader):
        feat_buf.clear()
        if cfg['is_iil']:
            model(imgs.to(DEVICE))
        else:
            model({'image': imgs.to(DEVICE), 'label': lbl.float().to(DEVICE)},
                  inference=True)
        if feat_buf:
            feats.append(feat_buf[0].numpy())
        labels.append(lbl.numpy())
        groups.append(grp.numpy())
        if i % 10 == 0:
            print(f'  batch {i}/{len(loader)}', flush=True)

    hook.remove()
    return (np.concatenate(feats),
            np.concatenate(labels),
            np.concatenate(groups))


# ─────────────────────────────────────────────────────────────────────────────
# Standard Grad-CAM  (Selvaraju et al., ICCV 2017)
#
# cam = ReLU( sum_k  alpha_k * A_k )
# alpha_k = (1/Z) * sum_{i,j} d score / d A_k_{ij}   (global-avg-pooled grad)
#
# Score = pre-sigmoid logit for the "fake" class.  Using the raw logit rather
# than the sigmoid output avoids gradient saturation for confident predictions.
# ─────────────────────────────────────────────────────────────────────────────

import torch.nn.functional as _F


class GradCAM:
    """Standard Grad-CAM attached to a single target conv layer."""

    def __init__(self, model, target_layer, is_iil):
        self.model    = model
        self.is_iil   = is_iil
        self._act     = None
        self._grad    = None
        self._fh = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, '_act', o.detach()))
        self._bh = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, '_grad', go[0].detach()))

    def remove(self):
        self._fh.remove()
        self._bh.remove()

    def __call__(self, img_t, label=1):
        """img_t: (1,C,H,W) on DEVICE.  label: true class (1=fake, 0=real) —
        GradCAM backprops from the score for the true class, not always the
        fake-class logit, so real images highlight evidence FOR realness
        (negative of the fake logit) rather than the (near-zero, uninformative)
        gradient of a confidently-low fake score.
        Returns np.ndarray (H,W) in [0,1]."""
        self._act = self._grad = None
        self.model.zero_grad()
        inp = img_t.detach().requires_grad_(True)

        # ── forward: obtain pre-sigmoid "fakeness" logit ───────────────────
        if self.is_iil:
            buf = []
            h = self.model.sigmoid.register_forward_hook(
                lambda m, i, o: buf.append(i[0]))
            self.model(inp)
            h.remove()
            fake_score = buf[0].squeeze() if buf else inp.sum() * 0.0
        else:
            dummy = torch.zeros(inp.shape[0], device=inp.device)
            fake_score = self.model(
                {'image': inp, 'label': dummy}, inference=True)['cls'].squeeze()

        # true-class score: fake-class score as-is, real-class score is its
        # negation (pushes the gradient toward evidence for "real")
        score = fake_score if label == 1 else -fake_score

        # ── backward ──────────────────────────────────────────────────────
        score.backward()

        if self._act is None or self._grad is None:
            h, w = img_t.shape[-2:]
            return np.zeros((max(h // 32, 1), max(w // 32, 1)), dtype=np.float32)

        # ── standard Grad-CAM formula ─────────────────────────────────────
        alpha = self._grad.mean(dim=[2, 3], keepdim=True)          # (1,C,1,1)
        cam   = _F.relu((alpha * self._act).sum(dim=1)).squeeze()   # (H,W)
        cam   = cam.cpu().float().numpy()
        if cam.ndim == 0 or cam.max() < 1e-8:
            return np.zeros((1, 1), dtype=np.float32)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def _get_cam_layer(model, model_name, cfg):
    """Return the conv layer to hook for GradCAM."""
    cam_path = cfg['cam_hook_path']
    if 'blocks' in cam_path.lower():          # EffB4: hook last MBConv block
        blocks = get_attr(model, cam_path)
        return list(blocks)[-1]
    return get_attr(model, cam_path)


def overlay_cam(img_rgb, cam, alpha=0.62):
    """Blend a GradCAM heatmap onto an RGB image using the standard JET colormap."""
    h, w   = img_rgb.shape[:2]
    cam_r  = cv2.resize(cam.astype(np.float32), (w, h))
    # Sharpen contrast: stretch top 80% of activations
    cam_r  = np.clip((cam_r - 0.2) / 0.8, 0, 1)
    heat   = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat   = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.clip(alpha * heat + (1.0 - alpha) * img_rgb, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Attention grid: 6 groups × (real + fake) × 4 models
# ─────────────────────────────────────────────────────────────────────────────

DISP_SIZE = 224  # display size for all images in the grid

def tensor_to_rgb(tensor, is_iil):
    """Invert normalization → uint8 (H,W,3)."""
    t = tensor.squeeze().cpu()
    if is_iil:
        # Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])  →  x*2-1
        img = (t.permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
    else:
        # albumentations normalize: mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5) typically
        # but let's just undo whatever it is by clipping
        img = t.permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def build_attention_grid(csv_path, models_dict, cfgs_dict):
    """
    Returns list of rows; each row: {group_name, real_item, fake_item}
    Each item: {orig_rgb, attn_overlays: {model_name: overlay_rgb}, label, pred}

    Sample selection: one random image per (group, label) cell, seed=17.
    """
    df = pd.read_csv(csv_path)

    # build GradCAM objects per model
    gcams = {name: GradCAM(model,
                           _get_cam_layer(model, name, cfgs_dict[name]),
                           cfgs_dict[name]['is_iil'])
             for name, model in models_dict.items()}

    # Groups 2, 5 = Female-Dark / Male-Dark (Skin Tone Group==2, score 7-10);
    # groups 0, 3 = Female-Light / Male-Light (Skin Tone Group==0, score 1-3).
    # No race label exists in this benchmark (Skin Tone is a numeric ITA-style
    # score, not an annotated race), so bias toward the extreme of the score
    # within each bucket to reduce ambiguous/borderline presentation, and
    # spread explicitly across the 5 predicted-age buckets (dataset is
    # dominated ~50% by bucket 2) so the grid doesn't default to one age band.
    DARK_GROUPS  = {2, 5}
    LIGHT_GROUPS = {0, 3}
    # Manual override for the two Dark-skin-tone groups: even at the extreme
    # of the Skin Tone score (==10, the max), the majority of candidates are
    # not visibly Black (verified by eye against a 9-image contact sheet per
    # cell — the score is confounded by photo lighting/exposure, not a clean
    # race proxy, and this benchmark has no race/ethnicity label at all).
    # These four rows were hand-picked from the Skin Tone==10 pool as clearly
    # representative rather than left to chance.
    MANUAL_OVERRIDE = {
        (5, 0): '/AI_Face_imagesV2/Real/imdb_wiki/imdb/30/nm0252230_rm2919095808_1977-7-10_2013_face1.jpg',
        (2, 0): '/AI_Face_imagesV2/Real/imdb_wiki/imdb/18/nm0711118_rm2503574784_1948-6-19_2010_face1.jpg',
        (5, 1): '/AI_Face_imagesV2/deepfakes/dfd/fake/0_13_26__walking_down_street_outside_angry__CJALTDKT_111.png',
        (2, 1): '/AI_Face_imagesV2/GANs/ProGAN images/zip060000/060564.png',
    }
    sample_rows = {}
    for g in range(6):
        for lbl in [0, 1]:
            idx = g * 2 + lbl

            if (g, lbl) in MANUAL_OVERRIDE:
                match = df[df['Image Path'] == MANUAL_OVERRIDE[(g, lbl)]]
                sample_rows[(g, lbl)] = match.iloc[0]
                print(f'  Group {g} label {lbl}: manual override')
                continue

            age_target = idx % 5
            base = df[(df['Intersection'] == g) & (df['Target'] == lbl)]

            cand = base[base['Predicted Age'] == age_target]
            level = 'age+skin-extreme'
            if g in DARK_GROUPS:
                strict = cand[cand['Skin Tone'] >= 9]
            elif g in LIGHT_GROUPS:
                strict = cand[cand['Skin Tone'] <= 2]
            else:
                strict = cand
            if len(strict) == 0:
                strict = cand
                level = 'age-only'
            if len(strict) == 0:
                strict = base
                level = 'group+label-only (fallback)'

            sample_rows[(g, lbl)] = strict.sample(1, random_state=777 + idx).iloc[0]
            print(f'  Group {g} label {lbl}: selected (age target {age_target}, {level}, n_candidates={len(strict)})')

    rows = []
    for g in range(6):
        items = {}
        for lbl in [0, 1]:
            row = sample_rows[(g, lbl)]
            path = resolve_path(row['Image Path'])
            try:
                pil = Image.open(path).convert('RGB')
            except Exception:
                pil = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))

            orig_rgb = np.array(pil.resize((DISP_SIZE, DISP_SIZE)))

            attn_overlays = {}
            for name, model in models_dict.items():
                is_iil = cfgs_dict[name]['is_iil']
                if is_iil:
                    tensor = IIL_TRANSFORMS(pil).unsqueeze(0).to(DEVICE)
                else:
                    arr = np.array(pil)
                    tensor = BENCH_TRANSFORMS(image=arr)['image'].unsqueeze(0).to(DEVICE)
                cam = gcams[name](tensor, label=lbl)
                attn_overlays[name] = overlay_cam(orig_rgb, cam)

            items[lbl] = {
                'orig_rgb': orig_rgb,
                'attn_overlays': attn_overlays,
                'label': int(lbl),
                'group': g,
            }
        rows.append(items)

    for gcam in gcams.values():
        gcam.remove()
    return rows


def save_attention_grid(rows, model_names, out_path, title=None):
    """
    Combined real + fake, side-by-side layout.

    Cols: [row-labels] | [6 real groups] | [spacer] | [6 fake groups]
    Rows: [block-header] [group-names] [Orig] [model rows…]
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    plt.rcParams.update({'font.family': 'serif'})

    n_groups       = len(rows)
    n_models       = len(model_names)
    rows_per_block = 1 + n_models      # orig + model rows

    cell    = 1.0
    lw      = 1.10   # wider label column for multi-word epoch labels
    spacer  = 0.35
    hdr_h   = 0.50

    n_img_cols = n_groups
    total_cols = 1 + n_img_cols + 1 + n_img_cols
    total_rows = 2 + rows_per_block

    col_widths = (
        [lw / cell]
        + [1.0] * n_img_cols
        + [spacer / cell]
        + [1.0] * n_img_cols
    )
    row_heights = (
        [hdr_h / cell * 0.55]
        + [hdr_h / cell * 0.45]
        + [1.0] * rows_per_block
    )

    fig_w = lw + 2 * n_groups * cell + spacer
    fig_h = hdr_h + rows_per_block * cell + 0.3

    gs = gridspec.GridSpec(
        total_rows, total_cols,
        height_ratios=row_heights,
        width_ratios=col_widths,
        wspace=0.02, hspace=0.04,
    )
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('white')

    row_labels = ['Original'] + [DISPLAY_NAMES[n] for n in model_names]

    def _block_col0(block):
        return 1 + block * (n_img_cols + 1)

    block_colors = {0: '#1f5fa6', 1: '#d62728'}
    block_labels = {0: 'Real', 1: 'Fake'}
    for block in range(2):
        c0 = _block_col0(block)
        ax_bt = fig.add_subplot(gs[0, c0:c0 + n_img_cols])
        ax_bt.text(0.5, 0.5, block_labels[block],
                   ha='center', va='center',
                   fontsize=11, fontweight='bold',
                   color=block_colors[block],
                   transform=ax_bt.transAxes)
        ax_bt.axis('off')

    for block in range(2):
        c0 = _block_col0(block)
        for g_idx in range(n_groups):
            ax = fig.add_subplot(gs[1, c0 + g_idx])
            ax.text(0.5, 0.3, GROUP_NAMES[g_idx],
                    ha='center', va='center', fontsize=8,
                    fontweight='bold', transform=ax.transAxes)
            ax.axis('off')

    for r in range(2):
        fig.add_subplot(gs[r, 0]).axis('off')

    for sub_row in range(rows_per_block):
        gs_row = 2 + sub_row

        ax_rl = fig.add_subplot(gs[gs_row, 0])
        label_text = row_labels[sub_row]
        ax_rl.text(0.95, 0.5, label_text,
                   ha='right', va='center', fontsize=8,
                   fontweight='bold' if sub_row == 0 else 'normal',
                   multialignment='center',
                   transform=ax_rl.transAxes)
        ax_rl.axis('off')

        for block, lbl in enumerate([0, 1]):
            c0 = _block_col0(block)
            for g_idx, items in enumerate(rows):
                item = items[lbl]
                ax = fig.add_subplot(gs[gs_row, c0 + g_idx])
                if sub_row == 0:
                    ax.imshow(item['orig_rgb'])
                else:
                    mname = model_names[sub_row - 1]
                    ax.imshow(item['attn_overlays'][mname])
                ax.axis('off')

    for r in range(total_rows):
        ax_sp = fig.add_subplot(gs[r, n_img_cols + 1])
        ax_sp.axis('off')

    _title = title or 'GradCAM Attention Maps — Real & Fake per Demographic Group'
    fig.suptitle(_title, fontsize=11, fontweight='bold', y=1.002)
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close()
    print(f'  Saved → {out_path}')


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    csv_path   = os.path.join(DATA_DIR, 'Annotations/test_data.csv')
    model_names = ['efficientnet', 'dag_fdd', 'fair_df_detector', 'iil']

    # Load all models
    models_dict = {}
    for name in model_names:
        print(f'\nLoading {DISPLAY_NAMES[name]}…')
        models_dict[name] = load_model(name, MODEL_CFG[name])

    # ── Part 1: Feature extraction for UMAP ──────────────────────────────────
    print('\n=== Extracting features for UMAP ===')
    for name in model_names:
        out = f'/tmp/umap_data_{name}.npz'
        if os.path.exists(out):
            print(f'  {DISPLAY_NAMES[name]}: skipping (already exists)')
            continue
        print(f'\n  {DISPLAY_NAMES[name]}')
        feats, labels, groups = extract_features(
            name, models_dict[name], MODEL_CFG[name], csv_path, args.max_per_cell)
        np.savez(out, feats=feats, labels=labels, groups=groups)
        print(f'  Saved {out}  shape={feats.shape}')

    # ── Part 2: GradCAM attention maps ───────────────────────────────────────
    print('\n=== Building GradCAM attention maps ===')
    rows = build_attention_grid(csv_path, models_dict, MODEL_CFG)
    save_attention_grid(
        rows, model_names, '/tmp/fig_attention_raw.png',
        title='GradCAM Attention Maps — Real & Fake per Demographic Group',
    )
    print('Done.')
