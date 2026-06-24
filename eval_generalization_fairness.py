"""
Distribution-shift fairness evaluation for all AI-Face benchmark models + IIL.

Metrics per model × dataset (on AI-Face demographically annotated subsets):
  AUC, FPR
  inter-FMEO, skin-FMEO, gen-FMEO   (max-min FPR across groups)
  inter-FEO,  skin-FEO,  gen-FEO    (sum |FPR_g-FPR_all|+|TPR_g-TPR_all|)

ViT-B/16 and UnivFD are excluded: they are not in the DETECTOR registry and
require separate CLIP/ViT inference pipelines.

Run from the IIL directory:
  python eval_generalization_fairness.py --gpu 0 --batch_size 16
"""

import sys, os, argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data_utils
from PIL import Image
from sklearn.metrics import roc_auc_score

IIL_DIR   = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.abspath(os.path.join(IIL_DIR, '../AI-Face-FairnessBench/training'))
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, IIL_DIR)   # ifr/models.py must shadow BENCH_DIR/models/

import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms as tv_transforms
import loss.bal_loss as _bal_mod

ANNOT_CSV      = os.path.join(os.path.dirname(IIL_DIR), 'mwp', 'dataset',
                               'Annotations', 'test_deepfakes_real.csv')
IMG_PREFIX_IN  = '/AI_Face_imagesV2/deepfakes/'
IMG_PREFIX_OUT = os.path.join(os.path.dirname(IIL_DIR), 'mwp', 'dataset', 'deepfakes') + '/'

DATASETS   = ['celebdf', 'dfd', 'dfdc', 'ff++']
PRETRAINED = os.path.join(BENCH_DIR, 'pretrained')
IIL_CKPT   = os.path.join(IIL_DIR, 'log', 'ai_face',
                           'iil_irm0.05_rex3.00', 'run_0_checkpoint_epoch11.pth')

# (display_name, detector_key, ckpt_name, softmax_output)
# softmax_output=True → out['cls'] is (N,2) logits; take[:,1] for P(fake)
# softmax_output=False → out['cls'] is (N,) or (N,1) logits; apply sigmoid
BENCH_MODELS = [
    ('Xception',     'xception',         'xception.pth',     False),
    ('EfficientNet', 'efficientnet',      'efficientnet.pth', False),
    ('F3Net',        'f3net',            'f3net.pth',        False),
    ('SPSL',         'spsl',             'spsl.pth',         False),
    ('SRM',          'srm',              'srm.pth',          True),
    ('UCF',          'ucf',              'ucf.pth',          False),
    ('CORE',         'core',             'core.pth',         True),
    ('DAW-FDD',      'daw_fdd',          'daw_fdd.pth',      False),
    ('DAG-FDD',      'dag_fdd',          'dag_fdd.pth',      False),
    ('PG-FDD',       'fair_df_detector', 'pg_fdd.pth',       False),
]

IIL_TRANSFORM = tv_transforms.Compose([
    tv_transforms.Resize((299, 299)),
    tv_transforms.ToTensor(),
    tv_transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

BENCH_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


class DatasetIIL(data_utils.Dataset):
    def __init__(self, paths, labels):
        self.paths  = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert('RGB')
        except Exception:
            img = Image.fromarray(np.zeros((299, 299, 3), dtype=np.uint8))
        return IIL_TRANSFORM(img), self.labels[idx]


class DatasetBench(data_utils.Dataset):
    def __init__(self, paths, labels):
        self.paths  = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = np.array(Image.open(self.paths[idx]).convert('RGB'))
        except Exception:
            img = np.zeros((256, 256, 3), dtype=np.uint8)
        return BENCH_TRANSFORM(image=img)['image'], self.labels[idx]


def patch_ldam(device):
    def _ldam_init(self, cls_num_list, max_m=0.5, weight=None, s=30):
        import torch.nn as nn
        nn.Module.__init__(self)
        self.device = device
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num_list))
        m_list = m_list * (max_m / np.max(m_list))
        self.m_list = torch.FloatTensor(m_list).to(device)
        self.s = s
        self.weight = weight
    _bal_mod.LDAMLoss.__init__ = _ldam_init


def patch_torch_load_xception():
    """F3Net/SPSL load xception-b5690688.pth in __init__ only for conv1.weight;
    always stub it — the real weights come from f3net.pth/spsl.pth loaded later."""
    _orig = torch.load
    def _patched(path, *a, **kw):
        if 'xception-b5690688' in str(path):
            return {'conv1.weight': torch.zeros(32, 3, 3, 3)}
        return _orig(path, *a, **kw)
    torch.load = _patched
    return _orig


@torch.no_grad()
def run_iil(model, paths, labels, device, batch_size):
    ds     = DatasetIIL(paths, labels)
    loader = data_utils.DataLoader(ds, batch_size=batch_size,
                                   num_workers=4, pin_memory=False)
    all_probs, all_labels = [], []
    for imgs, lbls in loader:
        probs = model(imgs.to(device)).flatten().cpu()
        all_probs.append(probs.numpy())   # XceptionDetector already applies sigmoid
        all_labels.append(lbls.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


@torch.no_grad()
def run_bench(model, paths, labels, device, batch_size, softmax_out=False):
    ds     = DatasetBench(paths, labels)
    loader = data_utils.DataLoader(ds, batch_size=batch_size,
                                   num_workers=4, pin_memory=False)
    all_probs, all_labels = [], []
    for imgs, lbls in loader:
        imgs    = imgs.to(device)
        dummy_l = lbls.to(device)
        dummy_i = torch.zeros_like(dummy_l)
        try:
            out = model({'image': imgs, 'label': dummy_l,
                         'intersec_label': dummy_i}, inference=True)
        except Exception:
            out = model({'image': imgs, 'label': dummy_l,
                         'intersec_label': dummy_i})
        logits = out['cls'].cpu()
        if softmax_out:
            probs = F.softmax(logits, dim=-1)[:, 1]
        else:
            probs = torch.sigmoid(logits.flatten())
        all_probs.append(probs.numpy())
        all_labels.append(lbls.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def load_bench_model(display, key, ckpt_name, device):
    orig = patch_torch_load_xception()
    try:
        model = DETECTOR[key]().to(device)
    finally:
        torch.load = orig
    ckpt_path = os.path.join(PRETRAINED, ckpt_name)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    msd   = model.state_dict()
    state = {k: v for k, v in state.items()
             if k not in msd or v.shape == msd[k].shape}
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f'  Loaded {display}')
    return model


# ── Fairness metrics ──────────────────────────────────────────────────────────

def _group_fpr(probs, labels, groups):
    """FPR per group — requires only real images (for FMEO)."""
    fprs = {}
    for g in sorted(set(groups)):
        real = (groups == g) & (labels == 0)
        if real.sum() > 0:
            fprs[g] = float(np.mean(probs[real] > 0.5))
    return fprs


def _group_rates(probs, labels, groups):
    """FPR and TPR per group — requires both real and fake (for FEO)."""
    rates = {}
    for g in sorted(set(groups)):
        mask = groups == g
        real = mask & (labels == 0)
        fake = mask & (labels == 1)
        if real.sum() > 0 and fake.sum() > 0:
            rates[g] = (float(np.mean(probs[real] > 0.5)),
                        float(np.mean(probs[fake] > 0.5)))
    return rates


def fmeo(probs, labels, groups):
    """max(FPR_g) - min(FPR_g) — includes all groups with real images."""
    fprs = list(_group_fpr(probs, labels, groups).values())
    return (max(fprs) - min(fprs)) * 100 if len(fprs) >= 2 else float('nan')


def feo(probs, labels, groups):
    """Sum_g |FPR_g - FPR_all| + |TPR_g - TPR_all| — groups with real+fake only."""
    real_mask, fake_mask = labels == 0, labels == 1
    fpr_all = float(np.mean(probs[real_mask] > 0.5)) if real_mask.sum() > 0 else 0.0
    tpr_all = float(np.mean(probs[fake_mask] > 0.5)) if fake_mask.sum() > 0 else 0.0
    return sum(abs(fpr_g - fpr_all) + abs(tpr_g - tpr_all)
               for fpr_g, tpr_g in _group_rates(probs, labels, groups).values()) * 100


def compute_all(probs, labels, inter_g, skin_g, gen_g):
    auc = roc_auc_score(labels, probs) * 100
    fpr = np.mean(probs[labels == 0] > 0.5) * 100
    return {
        'AUC':        auc,
        'FPR':        fpr,
        'inter_FMEO': fmeo(probs, labels, inter_g),
        'skin_FMEO':  fmeo(probs, labels, skin_g),
        'gen_FMEO':   fmeo(probs, labels, gen_g),
        'inter_FEO':  feo(probs, labels, inter_g),
        'skin_FEO':   feo(probs, labels, skin_g),
        'gen_FEO':    feo(probs, labels, gen_g),
    }


# ── Setup ─────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--gpu',        type=int, default=0)
parser.add_argument('--batch_size', type=int, default=16)
args = parser.parse_args()

device = torch.device(f'cuda:{args.gpu}')
patch_ldam(device)

print('Loading annotations...')
df = pd.read_csv(ANNOT_CSV)
df['local_path'] = df['Image Path'].str.replace(
    IMG_PREFIX_IN, IMG_PREFIX_OUT, regex=False)
df['dataset'] = df['Image Path'].str.extract(
    r'/deepfakes/([^/]+)/', expand=False)

# ── Load models ───────────────────────────────────────────────────────────────

print('\nLoading IIL...')
from models import XceptionDetector
iil_model = XceptionDetector(num_classes=1).to(device)
state = torch.load(IIL_CKPT, map_location=device, weights_only=False)
state = {k.replace('module.', '', 1): v for k, v in state.items()}
iil_model.load_state_dict(state)
iil_model.eval()

os.chdir(BENCH_DIR)
from detectors import DETECTOR

print('\nLoading benchmark models...')
loaded_bench = []
for display, key, ckpt, softmax in BENCH_MODELS:
    try:
        m = load_bench_model(display, key, ckpt, device)
        loaded_bench.append((display, m, softmax))
    except Exception as e:
        print(f'  [skip] {display}: {e}')

ALL_MODELS = [('IIL (ours)', iil_model, None)] + loaded_bench

# ── Evaluate ─────────────────────────────────────────────────────────────────

METRICS = ['AUC', 'FPR', 'inter_FMEO', 'skin_FMEO', 'gen_FMEO',
           'inter_FEO', 'skin_FEO', 'gen_FEO']

results = {name: {} for name, _, _ in ALL_MODELS}

for ds_name in DATASETS:
    sub = df[df['dataset'] == ds_name].copy()
    sub = sub[sub['local_path'].apply(os.path.exists)]
    if len(sub) == 0:
        print(f'\n{ds_name}: no annotated images, skipping')
        continue
    print(f'\n=== {ds_name}: {len(sub)} annotated images ===')
    paths   = sub['local_path'].values
    labels  = sub['Target'].values
    inter_g = sub['Intersection'].values
    skin_g  = sub['Skin Tone Group'].values
    gen_g   = sub['Predicted Gender'].values

    for model_name, model, softmax in ALL_MODELS:
        print(f'  {model_name}...', flush=True)
        try:
            if softmax is None:
                probs, lbls = run_iil(model, paths, labels, device, args.batch_size)
            else:
                probs, lbls = run_bench(model, paths, labels, device,
                                        args.batch_size, softmax_out=softmax)
            m = compute_all(probs, lbls, inter_g, skin_g, gen_g)
            results[model_name][ds_name] = m
            print(f'    AUC={m["AUC"]:.2f}%  FPR={m["FPR"]:.2f}%'
                  f'  i-FMEO={m["inter_FMEO"]:.2f}%'
                  f'  s-FMEO={m["skin_FMEO"]:.2f}%'
                  f'  g-FMEO={m["gen_FMEO"]:.2f}%')
        except Exception as e:
            print(f'    [error] {e}')
    torch.cuda.empty_cache()

# ── Summary ───────────────────────────────────────────────────────────────────

MODEL_NAMES = [n for n, _, _ in ALL_MODELS]

out_path = os.path.join(IIL_DIR, 'log', 'ai_face',
                        'iil_irm0.05_rex3.00', 'generalization_fairness_results.txt')
os.makedirs(os.path.dirname(out_path), exist_ok=True)

lines = ['Distribution-shift fairness results — all AI-Face benchmark models',
         'Computed on AI-Face demographically annotated subsets\n']

for ds in DATASETS:
    lines.append(f'\n=== {ds} ===')
    hdr = f"{'Model':<16}" + ''.join(f'{m:>13}' for m in METRICS)
    lines.append(hdr)
    lines.append('-' * len(hdr))
    for mname in MODEL_NAMES:
        row = f'{mname:<16}'
        if ds in results[mname]:
            r = results[mname][ds]
            row += ''.join(f'{r[m]:12.2f}%' for m in METRICS)
        else:
            row += ''.join(f'{"--":>13}' for _ in METRICS)
        lines.append(row)

output = '\n'.join(lines)
print('\n\n' + output)
with open(out_path, 'w') as f:
    f.write(output + '\n')
print(f'\nSaved to {out_path}')
