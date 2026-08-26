import sys, os, re, io, tempfile
import torch
import numpy as np
import torch.utils.data as data_utils
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
from contextlib import redirect_stdout
import argparse
import logging
import time

from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score, roc_curve
)

from iil import IFR, mmd_feature_penalty
from models import XceptionDetector
from train_loader import AIFaceDataset

# acc_fairness lives in the AI-Face benchmark directory
_BENCH = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                      '../AI-Face-FairnessBench/training'))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
from fairness_metrics import acc_fairness

INTER_TO_ATTR = {
    0: 'nomale,skintone1', 1: 'nomale,skintone2', 2: 'nomale,skintone3',
    3: 'male,skintone1',   4: 'male,skintone2',   5: 'male,skintone3',
}
AGE_MAP  = {0: 'child', 1: 'young', 2: 'adult', 3: 'middle', 4: 'senior'}
ATTR_LIST = [['nomale', 'male'],
             ['skintone1', 'skintone2', 'skintone3'],
             ['child', 'young', 'adult', 'middle', 'senior']]


def _save_npy(savedir, logits, labels, inters, ages):
    os.makedirs(savedir, exist_ok=True)
    for idx, name in INTER_TO_ATTR.items():
        m = (inters == idx)
        np.save(os.path.join(savedir, f'{name}labels.npy'),      labels[m])
        np.save(os.path.join(savedir, f'{name}predictions.npy'), logits[m])
    for idx, name in AGE_MAP.items():
        m = (ages == idx)
        np.save(os.path.join(savedir, f'{name}labels.npy'),      labels[m])
        np.save(os.path.join(savedir, f'{name}predictions.npy'), logits[m])


def dp(outputs, sens):
    """Differentiable demographic parity loss (training only)."""
    groups = sens.unique()
    group_means = torch.stack([
        torch.mean(outputs[sens == g]) for g in groups if (sens == g).any()
    ])
    return torch.max(group_means) - torch.min(group_means)


def fpr_parity(outputs, labels, sens):
    """Max FPR gap across intersection groups on real images only.
    Directly penalises the skin-tone FPR disparity that DP alone misses."""
    real_mask = (labels < 0.5)
    if real_mask.sum() == 0:
        return outputs.sum() * 0.0
    groups = sens[real_mask].unique()
    if len(groups) < 2:
        return outputs.sum() * 0.0
    group_fprs = torch.stack([
        outputs[real_mask & (sens == g)].mean()
        for g in groups
    ])
    return torch.max(group_fprs) - torch.min(group_fprs)


def make_balanced_sampler(dataset):
    """WeightedRandomSampler that equalizes the 6 intersection groups per epoch."""
    from collections import Counter
    if isinstance(dataset, data_utils.Subset):
        base = dataset.dataset
        groups = base.annotations.iloc[dataset.indices]['Intersection'].values
    else:
        groups = dataset.annotations['Intersection'].values
    counts = Counter(groups)
    weights = [1.0 / counts[g] for g in groups]
    return data_utils.WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float),
        num_samples=len(weights),
        replacement=True,
    )


def bce_with_label_smoothing(outputs, labels, smoothing=0.1):
    labels = labels * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy(outputs, labels)


def ifr_training(dataset_loader, model, ifr_criterion, logger, penalty_coefficient,
                 data_fitting_loss, lr=1e-5, num_epochs=10,
                 use_fpr_loss=True, use_irm=True, checkpoint_path=None,
                 mid_epoch_save_interval=500, start_epoch=0,
                 resume_state=None, val_loader=None, early_stop_acc=0.85,
                 use_feat_invariance=False, lambda_feat_mmd=0.0):
    """
    Algorithm 1 — INV-REG Training (ICCV 2023).

    Epoch 0 (pre-training):
        Train Φ and f on classification loss only, no partition / IFR.
        This gives the feature extractor a meaningful initialisation before
        partition learning begins (Step 3 of Algorithm 1).

    Epochs 1+ (repeat loop):
        Each batch executes one iteration of the inner loop:
            Step 1 — Partition Learning (Eq. 4):
                IFR.learn_partition() gradient-ascends on soft partition
                logits with detached features to find worst-case P*.
            Step 2 — Feature Learning (Eq. 6):
                IFR.ifr_loss() computes between-partition feature variance
                with live features so gradients flow back to Φ.
        The DP loss on known demographic labels is added alongside L_IFR.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    if resume_state is not None:
        optimizer.load_state_dict(resume_state['optimizer'])
        scheduler.load_state_dict(resume_state['scheduler'])
        logger.info(f"Restored optimizer and scheduler state from epoch {start_epoch - 1}")

    model.train()
    for epoch in range(start_epoch, num_epochs):
        # IRM/REx (Step 1 partition learning + Step 2 invariance) still waits for
        # epoch 0's pretrain warmup regardless of use_irm, matching Algorithm 1's
        # rationale (partition learning needs a meaningfully-initialized encoder).
        # The FPR/DP parity loss has no such dependency, so use_fpr_loss applies
        # from epoch 0 if enabled — this only matters for ablation Variant C
        # (FPR loss without IRM), which the default (both True) never exercises.
        epoch_use_irm = use_irm and (epoch > 0)
        epoch_use_fpr = use_fpr_loss
        # Gated to epoch>0 like IRM, not epoch 0 like FPR/DP: this term also
        # backprops into Phi, and matching group means against a still-randomly-
        # initialized encoder (epoch 0) risks fighting the classification
        # warmup the same way ungated IRM would. Judgment call, not verified
        # against a real ablation of this specific choice.
        epoch_use_feat_mmd = use_feat_invariance and (epoch > 0)

        for i, (images, labels, intersections, _ages) in enumerate(dataset_loader):
            images = images.to(device_gpu)
            labels = labels.float().to(device_gpu)
            intersections = intersections.to(device_gpu)

            optimizer.zero_grad()

            if epoch_use_feat_mmd:
                features, outputs = model(images, return_features=True)
                outputs = outputs.flatten()
            else:
                outputs = model(images).flatten()

            loss = data_fitting_loss(outputs, labels)

            if epoch_use_irm:
                # Algorithm 1 lines 6-11:
                #   Step 1 (REx): learn worst-case group partition (detached outputs)
                #   Step 2 (IRMv1): invariant loss across found partition (live outputs)
                loss_ifr = ifr_criterion(outputs, labels, intersections)
                loss += penalty_coefficient * loss_ifr
            if epoch_use_fpr:
                loss_dp  = dp(outputs, intersections)
                loss_fpr = fpr_parity(outputs, labels, intersections)
                loss += penalty_coefficient * (loss_dp + loss_fpr)
            if epoch_use_feat_mmd:
                loss_mmd = mmd_feature_penalty(features, intersections)
                loss += lambda_feat_mmd * loss_mmd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if i % 10 == 0:
                mode = "IFR" if (epoch_use_irm or epoch_use_fpr or epoch_use_feat_mmd) else "pre-train"
                logger.info(
                    f"Epoch [{epoch}/{num_epochs}] [{mode}] Batch [{i}/{len(dataset_loader)}] "
                    f"Loss: {loss.item():.4f} LR: {scheduler.get_last_lr()[0]:.2e}"
                )
            if checkpoint_path and i > 0 and i % mid_epoch_save_interval == 0:
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(f"Epoch [{epoch}/{num_epochs}] Batch [{i}] Mid-epoch checkpoint saved.")

        scheduler.step()
        if checkpoint_path:
            base, ext = os.path.splitext(checkpoint_path)
            epoch_path = f"{base}_epoch{epoch}{ext}"
            torch.save(model.state_dict(), epoch_path)
            torch.save(model.state_dict(), checkpoint_path)
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }, f"{base}_resume.pth")
            logger.info(f"Epoch [{epoch}/{num_epochs}] Checkpoint saved: {epoch_path}")

        if val_loader is not None:
            m = evaluate_fairness(model, val_loader)
            logger.info(
                f"Epoch [{epoch}/{num_epochs}] Eval — "
                f"Acc:{m['Acc']:.4f} AUC:{m['AUC']:.4f} AP:{m['AP']:.4f} "
                f"EER:{m['EER']:.4f} FPR:{m['FPR']:.4f} | "
                f"inter FMEO:{m['inter_FMEO']} FDP:{m['inter_FDP']} "
                f"FOAE:{m['inter_FOAE']} FEO:{m['inter_FEO']} | "
                f"skin FMEO:{m['skin_FMEO']} | gen FMEO:{m['gen_FMEO']} | "
                f"age FMEO:{m['age_FMEO']}"
            )
            model.train()
            if m['Acc'] < early_stop_acc:
                logger.info(
                    f"Early stop: Acc {m['Acc']:.4f} dropped below {early_stop_acc}. "
                    f"Keeping checkpoint from epoch {epoch}."
                )
                break


def evaluate_fairness(model, dataset_loader):
    """Validation with full fairness metrics (acc_fairness pipeline)."""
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

    # Utility (from raw probabilities)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    ap  = average_precision_score(labels, probs)
    fpr_arr, tpr_arr, _ = roc_curve(labels, probs)
    eer = float(fpr_arr[np.argmin(np.abs(fpr_arr - (1 - tpr_arr)))])
    fpr = float(np.mean(probs[labels == 0] >= 0.5))

    # Fairness via acc_fairness() — requires logits (invert sigmoid)
    p_clip  = np.clip(probs, 1e-7, 1 - 1e-7)
    logits  = np.log(p_clip / (1 - p_clip))
    buf = io.StringIO()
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
    }


### Argument Parser
parser = argparse.ArgumentParser('IFR Fairness in Deepfake Detection')
parser.add_argument('--data', type=str, default='ai_face')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--n_epoch', type=int, default=20)
parser.add_argument('--lr', type=float, default=1e-5)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--lambda_irm', type=float, default=0.05,
                    help='IRMv1 penalty weight for feature learning (Eq. 2)')
parser.add_argument('--lambda_rex', type=float, default=0.05,
                    help='REx variance penalty weight for partition learning (Eq. 3)')
parser.add_argument('--n_partitions', type=int, default=3,
                    help='Number of partition subsets K')
parser.add_argument('--partition_steps', type=int, default=5,
                    help='Gradient ascent steps for partition learning')
parser.add_argument('--hyper_pent', type=float, default=1.0,
                    help='Overall fairness penalty coefficient (scales both DP and IFR losses)')
parser.add_argument('--ablation', type=str, default='False',
                    help='Legacy: True disables all fairness losses (sampler stays on). '
                         'Prefer --use_sampler/--use_fpr_loss/--use_irm for the Table 3 '
                         'component-ablation variants (A/B/C/D).')
parser.add_argument('--use_sampler', type=str, default='True',
                    help='Balanced (per-intersection-group) train sampler vs. plain shuffle')
parser.add_argument('--use_fpr_loss', type=str, default='True',
                    help='FPR/DP parity loss term (loss_fpr + loss_dp)')
parser.add_argument('--use_irm', type=str, default='True',
                    help='IRM/REx invariance loss term (loss_ifr); still gated to epoch>0 '
                         'for the pretrain warmup regardless of this flag')
parser.add_argument('--fixed_identity_partition', type=str, default='False',
                    help='Ablation variant E (reviewer iX9n): skip Step 1 (learned '
                         'worst-case partition) and use the identity group->subset '
                         'mapping instead, i.e. treat the predefined demographic groups '
                         'directly as IRM/REx environments. Requires n_partitions==n_groups.')
parser.add_argument('--use_feat_invariance', type=str, default='False',
                    help='Experimental: explicit representation-invariance term '
                         '(linear-kernel MMD between per-group and batch-mean features), '
                         'gated to epoch>0 like IRM. Not part of the submitted method — '
                         'validating whether it closes the gap on the group-decodability '
                         'probe (reviewer iX9n item 9) before considering a full retrain.')
parser.add_argument('--lambda_feat_mmd', type=float, default=0.0,
                    help='Weight for the feat-invariance MMD penalty (only used if '
                         '--use_feat_invariance True); not swept, picked for a cheap first check')
parser.add_argument('--prefix', type=str, default='exp')
parser.add_argument('--times', type=int, default=1)
parser.add_argument('--model', type=str, default='Xception')
parser.add_argument('--pretrained', type=str, default=None,
                    help='Path to checkpoint to fine-tune from')
parser.add_argument('--max_train_samples', type=int, default=None,
                    help='Randomly subsample training set to this many samples (for fast sweeps)')
parser.add_argument('--max_val_samples', type=int, default=None,
                    help='Randomly subsample val/test set to this many samples (for fast sweeps)')
parser.add_argument('--early_stop_acc', type=float, default=0.85,
                    help='Stop training if val Acc drops below this threshold (set to 0.0 to disable)')

try:
    args = parser.parse_args()
except:
    sys.exit(0)

device_gpu = torch.device('cuda:{}'.format(args.gpu))
penalty_coefficient = args.hyper_pent
ablation_bool = args.ablation.lower() == 'true'
use_sampler_bool  = args.use_sampler.lower() == 'true'
use_fpr_loss_bool = args.use_fpr_loss.lower() == 'true' and not ablation_bool
use_irm_bool      = args.use_irm.lower() == 'true' and not ablation_bool
use_feat_mmd_bool = args.use_feat_invariance.lower() == 'true' and not ablation_bool
fixed_identity_partition_bool = args.fixed_identity_partition.lower() == 'true'

train_transforms = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

test_transforms = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

train_set = AIFaceDataset(
    csv_path='dataset/Annotations/train_data.csv',
    root_dir='dataset/',
    transform=train_transforms
)
test_set = AIFaceDataset(
    csv_path='dataset/Annotations/test_data.csv',
    root_dir='dataset/',
    transform=test_transforms
)

if args.max_train_samples is not None and args.max_train_samples < len(train_set):
    indices = torch.randperm(len(train_set))[:args.max_train_samples]
    train_set = data_utils.Subset(train_set, indices.tolist())

if args.max_val_samples is not None and args.max_val_samples < len(test_set):
    indices = torch.randperm(len(test_set))[:args.max_val_samples]
    test_set = data_utils.Subset(test_set, indices.tolist())

if use_sampler_bool:
    train_sampler = make_balanced_sampler(train_set)
    dataset_loader = data_utils.DataLoader(
        train_set, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=24, pin_memory=True, prefetch_factor=4, persistent_workers=True
    )
else:
    dataset_loader = data_utils.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=24, pin_memory=True, prefetch_factor=4, persistent_workers=True
    )
test_loader = data_utils.DataLoader(
    test_set, batch_size=args.batch_size, shuffle=False, num_workers=24,
    pin_memory=True, prefetch_factor=4, persistent_workers=True
)

performances = []

for run_time in range(args.times):
    t_total = time.time()

    log_path = f'log/ai_face/{args.prefix}'
    os.makedirs(log_path, exist_ok=True)
    checkpoint_path = f'{log_path}/run_{run_time}_checkpoint.pth'
    resume_path = f'{log_path}/run_{run_time}_checkpoint_resume.pth'
    resuming = os.path.exists(resume_path)

    log_file = f'{log_path}/run_{run_time}.log'
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(f'run_{run_time}')
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_file, mode='a' if resuming else 'w')
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    sh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(fh)
    logger.addHandler(sh)

    model = XceptionDetector(num_classes=1).to(device_gpu)
    start_epoch = 0
    resume_state = None

    if resuming:
        saved = torch.load(resume_path, map_location=device_gpu, weights_only=False)
        state_dict = {k.replace("module.", "", 1): v for k, v in saved['model'].items()}
        model.load_state_dict(state_dict)
        start_epoch = saved['epoch'] + 1
        resume_state = {'optimizer': saved['optimizer'], 'scheduler': saved['scheduler']}
        logger.info(f"Resuming from epoch {start_epoch} (last completed: {saved['epoch']})")
    elif args.pretrained:
        state_dict = torch.load(args.pretrained, map_location=device_gpu, weights_only=False)
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        logger.info(f"Loaded pretrained weights from {args.pretrained}")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=[args.gpu])

    ifr_criterion = IFR(
        lambda_irm=args.lambda_irm,
        lambda_rex=args.lambda_rex,
        n_partitions=args.n_partitions,
        partition_steps=args.partition_steps,
        fixed_identity_partition=fixed_identity_partition_bool,
    )
    data_fitting_loss = bce_with_label_smoothing

    ifr_training(
        dataset_loader, model, ifr_criterion, logger, penalty_coefficient,
        data_fitting_loss, lr=args.lr, num_epochs=args.n_epoch,
        use_fpr_loss=use_fpr_loss_bool, use_irm=use_irm_bool, checkpoint_path=checkpoint_path,
        start_epoch=start_epoch, resume_state=resume_state,
        val_loader=test_loader, early_stop_acc=args.early_stop_acc,
        use_feat_invariance=use_feat_mmd_bool, lambda_feat_mmd=args.lambda_feat_mmd
    )

    torch.cuda.empty_cache()
    logger.info("All epochs done. Running final evaluation...")
    m = evaluate_fairness(model, test_loader)

    elapsed = time.time() - t_total
    logger.info(
        f'Final Run {run_time} — '
        f"Acc:{m['Acc']:.4f} AUC:{m['AUC']:.4f} AP:{m['AP']:.4f} "
        f"EER:{m['EER']:.4f} FPR:{m['FPR']:.4f} | "
        f"inter FMEO:{m['inter_FMEO']} FDP:{m['inter_FDP']} "
        f"FOAE:{m['inter_FOAE']} FEO:{m['inter_FEO']} | "
        f"skin FMEO:{m['skin_FMEO']} FDP:{m['skin_FDP']} "
        f"FOAE:{m['skin_FOAE']} FEO:{m['skin_FEO']} | "
        f"gen FMEO:{m['gen_FMEO']} FDP:{m['gen_FDP']} "
        f"FOAE:{m['gen_FOAE']} FEO:{m['gen_FEO']} | "
        f"age FMEO:{m['age_FMEO']} FDP:{m['age_FDP']} "
        f"FOAE:{m['age_FOAE']} FEO:{m['age_FEO']} | "
        f"Time:{elapsed:.2f}s"
    )
    performances.append([m['Acc'], m['AUC'], m['AP'], m['EER'], m['FPR']])

perf_arr = np.mean(performances, 0)
logger.info(
    f"Summary ({args.times} run(s)) — "
    f"Acc:{perf_arr[0]:.4f} AUC:{perf_arr[1]:.4f} AP:{perf_arr[2]:.4f} "
    f"EER:{perf_arr[3]:.4f} FPR:{perf_arr[4]:.4f}"
)
