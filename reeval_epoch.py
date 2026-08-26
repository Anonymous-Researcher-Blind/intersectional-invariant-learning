"""
Re-run train.py's own evaluate_fairness() on the FULL test set for a
specific already-saved epoch checkpoint, without touching the live
training process. Prints/logs in the exact same format as train.py's
own "Epoch [N/15] Eval — ..." line for direct comparability.

Usage:
  python reeval_epoch.py --checkpoint log/ai_face/iil_irm0.07_rex5.00/run_0_checkpoint_epoch2.pth --epoch_label 2
"""
import sys, os, re, io, argparse
import torch
import numpy as np
import torch.utils.data as data_utils
from torchvision import transforms
from contextlib import redirect_stdout
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, roc_curve

from models import XceptionDetector
from train_loader import AIFaceDataset

_BENCH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../AI-Face-FairnessBench/training'))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
from fairness_metrics import acc_fairness

INTER_TO_ATTR = {
    0: 'nomale,skintone1', 1: 'nomale,skintone2', 2: 'nomale,skintone3',
    3: 'male,skintone1',   4: 'male,skintone2',   5: 'male,skintone3',
}
AGE_MAP = {0: 'child', 1: 'young', 2: 'adult', 3: 'middle', 4: 'senior'}
ATTR_LIST = [['nomale', 'male'],
             ['skintone1', 'skintone2', 'skintone3'],
             ['child', 'young', 'adult', 'middle', 'senior']]


def _save_npy(savedir, logits, labels, inters, ages):
    os.makedirs(savedir, exist_ok=True)
    for idx, name in INTER_TO_ATTR.items():
        m = (inters == idx)
        np.save(os.path.join(savedir, f'{name}labels.npy'), labels[m])
        np.save(os.path.join(savedir, f'{name}predictions.npy'), logits[m])
    for idx, name in AGE_MAP.items():
        m = (ages == idx)
        np.save(os.path.join(savedir, f'{name}labels.npy'), labels[m])
        np.save(os.path.join(savedir, f'{name}predictions.npy'), logits[m])


def evaluate_fairness(model, dataset_loader, device_gpu):
    model.eval()
    all_probs, all_labels, all_inters, all_ages = [], [], [], []
    with torch.no_grad():
        for images, labels, inters, ages in dataset_loader:
            probs = model(images.to(device_gpu)).flatten().cpu()
            all_probs.append(probs)
            all_labels.append(labels)
            all_inters.append(inters)
            all_ages.append(ages)
    probs  = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    inters = torch.cat(all_inters).numpy()
    ages   = torch.cat(all_ages).numpy()

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    ap  = average_precision_score(labels, probs)
    fpr_arr, tpr_arr, _ = roc_curve(labels, probs)
    eer = float(fpr_arr[np.argmin(np.abs(fpr_arr - (1 - tpr_arr)))])
    fpr = float(np.mean(probs[labels == 0] >= 0.5))

    p_clip = np.clip(probs, 1e-7, 1 - 1e-7)
    logits = np.log(p_clip / (1 - p_clip))
    buf = io.StringIO()
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        _save_npy(d, logits, labels, inters, ages)
        with redirect_stdout(buf):
            acc_fairness(d + '/', ATTR_LIST)
    txt = buf.getvalue()

    def _floats(pat):
        h = re.search(pat, txt)
        return [float(h.group(i + 1)) for i in range(4)] if h else [None] * 4

    def _raw3(pat):
        h = re.search(pat, txt)
        return round(float(h.group(1)) * 100, 3) if h else None

    inter_fmeo, gen_fmeo, skin_fmeo, age_fmeo = _floats(
        r'inter_F_meo.*?:([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)')
    inter_fdp, gen_fdp, skin_fdp, age_fdp = _floats(
        r'inter_F_DP.*?:([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)')
    inter_foae, gen_foae, skin_foae, age_foae = _floats(
        r'inter_foae.*?:\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)')
    inter_feo = _raw3(r'F_G_inter.*?:\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)')
    gen_feo   = _raw3(r'of group_1:\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)')
    skin_feo  = _raw3(r'of group_2:\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)')
    age_feo   = _raw3(r'of group_3:\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)')

    return {
        'Acc': acc, 'AUC': auc, 'AP': ap, 'EER': eer, 'FPR': fpr,
        'inter_FMEO': inter_fmeo, 'inter_FDP': inter_fdp,
        'inter_FOAE': inter_foae, 'inter_FEO': inter_feo,
        'gen_FMEO':   gen_fmeo,   'gen_FDP':   gen_fdp,
        'gen_FOAE':   gen_foae,   'gen_FEO':   gen_feo,
        'skin_FMEO':  skin_fmeo,  'skin_FDP':  skin_fdp,
        'skin_FOAE':  skin_foae,  'skin_FEO':  skin_feo,
        'age_FMEO':   age_fmeo,   'age_FDP':   age_fdp,
        'age_FOAE':   age_foae,   'age_FEO':   age_feo,
    }, txt


parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--epoch_label', type=str, required=True)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=32)
args = parser.parse_args()

device_gpu = torch.device(f'cuda:{args.gpu}')

test_transforms = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])
test_set = AIFaceDataset(
    csv_path='dataset/Annotations/test_data.csv',
    root_dir='dataset/',
    transform=test_transforms
)
test_loader = data_utils.DataLoader(
    test_set, batch_size=args.batch_size, shuffle=False,
    num_workers=24, pin_memory=True, prefetch_factor=4, persistent_workers=True
)

model = XceptionDetector(num_classes=1).to(device_gpu)
state = torch.load(args.checkpoint, map_location=device_gpu, weights_only=False)
if isinstance(state, dict) and 'model' in state:
    state = state['model']
state = {k.replace('module.', '', 1): v for k, v in state.items()}
model.load_state_dict(state)

print(f'Loaded checkpoint: {args.checkpoint}')
print(f'Running full-test-set eval ({len(test_set)} images)...')

m, raw_txt = evaluate_fairness(model, test_loader, device_gpu)
print('\n--- RAW acc_fairness output (per-group breakdown) ---')
print(raw_txt)

line = (
    f"Epoch [{args.epoch_label}/15] Eval (FULL test set, re-run) — "
    f"Acc:{m['Acc']:.4f} AUC:{m['AUC']:.4f} AP:{m['AP']:.4f} "
    f"EER:{m['EER']:.4f} FPR:{m['FPR']:.4f} | "
    f"inter FMEO:{m['inter_FMEO']} FDP:{m['inter_FDP']} "
    f"FOAE:{m['inter_FOAE']} FEO:{m['inter_FEO']} | "
    f"skin FMEO:{m['skin_FMEO']} FDP:{m['skin_FDP']} "
    f"FOAE:{m['skin_FOAE']} FEO:{m['skin_FEO']} | "
    f"gen FMEO:{m['gen_FMEO']} FDP:{m['gen_FDP']} "
    f"FOAE:{m['gen_FOAE']} FEO:{m['gen_FEO']} | "
    f"age FMEO:{m['age_FMEO']} FDP:{m['age_FDP']} "
    f"FOAE:{m['age_FOAE']} FEO:{m['age_FEO']}"
)
print('\n' + line)
