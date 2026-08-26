"""
Full AI-Face test-split re-evaluation for all 10 baselines + IIL.

Uses the AI-Face benchmark's own fairness_metrics.acc_fairness() so the
FMEO/FDP/FOAE/FEO numbers are directly comparable to paper Table 2
(tab:results), which reports these same four metrics over Skin Tone,
Gender, Age, and Intersection groups on the full test split.

Reuses the already-validated model-loading/inference code from
eval_generalization_fairness.py (run_iil / run_bench), which returns a
final probability P(fake) per image for every model uniformly (already
resolved sigmoid vs softmax per architecture). acc_fairness expects raw
logits and applies its own sigmoid internally, so probabilities are
logit-transformed before being handed to it — this avoids re-implementing
per-model sigmoid/softmax handling a second time.

Run from the IIL directory:
  python eval_full_testsplit.py --gpu 0 --batch_size 32
"""

import sys, os, argparse, io, contextlib
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data_utils
from PIL import Image
from sklearn.metrics import roc_auc_score

IIL_DIR   = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.abspath(os.path.join(IIL_DIR, '../AI-Face-FairnessBench/training'))
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, IIL_DIR)

import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms as tv_transforms
import loss.bal_loss as _bal_mod

AI_FACE_DATASET_DIR = os.path.join(os.path.dirname(BENCH_DIR), 'dataset')
ANNOT_CSV      = os.path.join(AI_FACE_DATASET_DIR, 'Annotations', 'test_data.csv')
IMG_PREFIX_IN  = '/AI_Face_imagesV2/'
IMG_PREFIX_OUT = AI_FACE_DATASET_DIR + '/'

PRETRAINED = os.path.join(BENCH_DIR, 'pretrained')
IIL_CKPT   = os.path.join(IIL_DIR, 'checkpoints', 'iil_best_epoch11.pth')

# Some source subfolders were renamed on disk after the CSV was generated.
# Matches AIFaceDataset.PATH_REMAP in train_loader.py exactly — without this,
# ~52,875 of 329,309 test rows (DMs/GANs only) silently resolve to nonexistent
# paths and get dropped as "missing" even though the files are all present.
PATH_REMAP = {
    'DMs/CommercialTools':          'DMs/CommercialTools_CelebAHQ_processed',
    'DMs/latent_diffusion':         'DMs/latent_diffusion_FFHQ',
    'DMs/Palette':                  'DMs/Palette_CelebAHQ',
    'DMs/StableDiffusion1.5':       'DMs/StableDiffusion1.5_wiki_processed_process',
    'DMs/StableDiffusion_Inpainting': 'DMs/StableDiffusion_Inpainting_wiki_processed_process',
    'GANs/MMD_GAN':                 'GANs/MMD_GAN_CelebA',
    'GANs/STGAN':                   'GANs/STGAN_CelebA',
    'GANs/stylegan3':               'GANs/stylegan3_T_FFHQU_processed',
    'GANs/StyleGAN2':               'GANs/StyleGAN2_FFHQ',
    'GANs/taming_transformer_VQGAN': 'GANs/taming_transformer:VQGAN',
}


def apply_path_remap(relative_path):
    for csv_prefix, disk_prefix in PATH_REMAP.items():
        if relative_path.startswith(csv_prefix):
            return disk_prefix + relative_path[len(csv_prefix):]
    return relative_path

SCRATCH = os.path.join(IIL_DIR, 'log', 'ai_face', 'full_testsplit_scratch')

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
    A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ToTensorV2(),
])

# Intersection column (0-5) / Predicted Age column (0-4) -> acc_fairness attribute names.
# Matches AI-Face-FairnessBench/training/dataset/datasets_train.py's ImageDataset_Test mapping exactly.
INTER_NAMES = {
    0: 'nomale,skintone1', 1: 'nomale,skintone2', 2: 'nomale,skintone3',
    3: 'male,skintone1',   4: 'male,skintone2',   5: 'male,skintone3',
}
AGE_NAMES = {0: 'child', 1: 'young', 2: 'adult', 3: 'middle', 4: 'senior'}
ATTRIBUTE_LIST = [['nomale', 'male'],
                   ['skintone1', 'skintone2', 'skintone3'],
                   ['child', 'young', 'adult', 'middle', 'senior']]


class DatasetIIL(data_utils.Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels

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
        self.paths, self.labels = paths, labels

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
    loader = data_utils.DataLoader(ds, batch_size=batch_size, num_workers=8, pin_memory=False)
    all_probs, all_labels = [], []
    for imgs, lbls in loader:
        probs = model(imgs.to(device)).flatten().cpu()
        all_probs.append(probs.numpy())
        all_labels.append(lbls.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


@torch.no_grad()
def run_bench(model, paths, labels, device, batch_size, softmax_out=False):
    ds     = DatasetBench(paths, labels)
    loader = data_utils.DataLoader(ds, batch_size=batch_size, num_workers=8, pin_memory=False)
    all_probs, all_labels = [], []
    for imgs, lbls in loader:
        imgs    = imgs.to(device)
        dummy_l = lbls.to(device)
        dummy_i = torch.zeros_like(dummy_l)
        try:
            out = model({'image': imgs, 'label': dummy_l, 'intersec_label': dummy_i}, inference=True)
        except Exception:
            out = model({'image': imgs, 'label': dummy_l, 'intersec_label': dummy_i})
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
    state = {k: v for k, v in state.items() if k not in msd or v.shape == msd[k].shape}
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f'  Loaded {display}')
    return model


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def classification_summary(labels, probs):
    """Utility row (AUC/ACC/AP/EER/FPR) on the full test split, one model."""
    from fairness_metrics import classification_metrics
    auc, er, fpr, tpr, acc, ap, f_g, eer, pr, nr, fnr, tnr = classification_metrics(labels, probs)
    return {'AUC': auc * 100, 'ACC': acc * 100, 'AP': ap * 100, 'EER': eer * 100, 'FPR': fpr * 100}


# ── Setup ─────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=32)
args = parser.parse_args()

device = torch.device(f'cuda:{args.gpu}')
patch_ldam(device)
os.makedirs(SCRATCH, exist_ok=True)

print('Loading annotations...')
df = pd.read_csv(ANNOT_CSV)
df['local_path'] = (df['Image Path'].str.replace(IMG_PREFIX_IN, '', regex=False)
                     .apply(apply_path_remap)
                     .apply(lambda p: os.path.join(IMG_PREFIX_OUT, p)))
df = df[df['local_path'].apply(os.path.exists)].reset_index(drop=True)
print(f'{len(df)} annotated test images found on disk (of {len(pd.read_csv(ANNOT_CSV))} in CSV)')

paths  = df['local_path'].values
labels = df['Target'].values.astype(int)
inter  = df['Intersection'].values.astype(int)
age    = df['Predicted Age'].values.astype(int)

print('\nLoading IIL...')
from models import XceptionDetector
iil_model = XceptionDetector(num_classes=1).to(device)
state = torch.load(IIL_CKPT, map_location=device, weights_only=False)
state = {k.replace('module.', '', 1): v for k, v in state.items()}
iil_model.load_state_dict(state)
iil_model.eval()

os.chdir(BENCH_DIR)
from detectors import DETECTOR
from fairness_metrics import acc_fairness

print('\nLoading benchmark models...')
loaded_bench = []
for display, key, ckpt, softmax in BENCH_MODELS:
    try:
        m = load_bench_model(display, key, ckpt, device)
        loaded_bench.append((display, m, softmax))
    except Exception as e:
        print(f'  [skip] {display}: {e}')

ALL_MODELS = [('IIL (ours)', iil_model, None)] + loaded_bench

# ── Evaluate ─────────────────────────────────────────────────────────────

out_path = os.path.join(SCRATCH, '..', 'full_testsplit_results.txt')
results_lines = ['Full AI-Face test-split re-evaluation (FMEO/FDP/FOAE/FEO via acc_fairness)\n']

for model_name, model, softmax in ALL_MODELS:
    print(f'\n=== {model_name} ===', flush=True)
    if softmax is None:
        probs, lbls = run_iil(model, paths, labels, device, args.batch_size)
    else:
        probs, lbls = run_bench(model, paths, labels, device, args.batch_size, softmax_out=softmax)

    util = classification_summary(lbls, probs)
    print(f"  Utility: AUC={util['AUC']:.3f}% ACC={util['ACC']:.3f}% AP={util['AP']:.3f}% "
          f"EER={util['EER']:.3f}% FPR={util['FPR']:.3f}%")

    logit_probs = logit(probs)

    # Save per-subgroup npy files exactly as train_test.py does, then reuse
    # the official acc_fairness() for FMEO/FDP/FOAE/FEO.
    for i, name in INTER_NAMES.items():
        mask = inter == i
        np.save(os.path.join(SCRATCH, name + 'labels.npy'), lbls[mask])
        np.save(os.path.join(SCRATCH, name + 'predictions.npy'), logit_probs[mask])
    for a, name in AGE_NAMES.items():
        mask = age == a
        np.save(os.path.join(SCRATCH, name + 'labels.npy'), lbls[mask])
        np.save(os.path.join(SCRATCH, name + 'predictions.npy'), logit_probs[mask])

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        acc_fairness(SCRATCH + '/', ATTRIBUTE_LIST)
    fairness_stdout = buf.getvalue()
    print(fairness_stdout)

    for f in os.listdir(SCRATCH):
        if f.endswith('.npy'):
            os.remove(os.path.join(SCRATCH, f))

    results_lines.append(f'\n=== {model_name} ===')
    results_lines.append(f"Utility: AUC={util['AUC']:.3f}% ACC={util['ACC']:.3f}% AP={util['AP']:.3f}% "
                          f"EER={util['EER']:.3f}% FPR={util['FPR']:.3f}%")
    results_lines.append(fairness_stdout)

    torch.cuda.empty_cache()

with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(results_lines) + '\n')
print(f'\nSaved to {out_path}')
