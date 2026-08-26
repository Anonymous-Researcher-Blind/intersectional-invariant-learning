import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd


# ---------------------------------------------------------------------------
# Invariant loss primitives  (Eqs. 2 & 3)
# ---------------------------------------------------------------------------

def _bce(outputs, labels):
    """Numerically safe BCE."""
    return F.binary_cross_entropy(outputs.clamp(1e-7, 1 - 1e-7), labels)


def rex_loss(per_partition_losses: list, lambda_rex: float = 0.05) -> torch.Tensor:
    """
    REx invariant loss (Eq. 3):
        L_REx = Σ_k L_k  +  λ · Var({L_k})
    Used for Step 1 (partition learning) — easier to optimise per paper Section 5.4.
    """
    stack = torch.stack(per_partition_losses)
    return stack.sum() + lambda_rex * stack.var()


def irm_penalty_k(outputs_k: torch.Tensor, labels_k: torch.Tensor) -> torch.Tensor:
    """
    IRMv1 gradient penalty for one partition subset (Eq. 2 second term):
        ‖∇_{w=1.0} L_k(f∘Φ, w)‖²
    A scalar w multiplied onto the predictions creates a path for the gradient.
    """
    w = torch.ones(1, device=outputs_k.device, requires_grad=True)
    loss = _bce(outputs_k * w, labels_k)
    grad = autograd.grad(loss, w, create_graph=True)[0]
    return grad ** 2


def irm_loss(outputs_list: list, labels_list: list, lambda_irm: float = 0.05) -> torch.Tensor:
    """
    IRMv1 invariant loss (Eq. 2):
        L_IRMv1 = Σ_k L_k  +  λ · Σ_k ‖∇_{w=1.0} L_k‖²
    Used for Step 2 (feature learning) — better theoretical guarantees per paper.
    """
    cls = outputs_list[0].new_zeros(1)
    penalty = outputs_list[0].new_zeros(1)
    for out_k, lab_k in zip(outputs_list, labels_list):
        cls = cls + _bce(out_k, lab_k)
        penalty = penalty + irm_penalty_k(out_k, lab_k)
    return (cls + lambda_irm * penalty).squeeze()


# ---------------------------------------------------------------------------
# Feature-level (representation) invariance — NOT part of the original
# Algorithm 1. IRM/REx above only constrain the classifier's conditional
# RISK to be stable across partitions; they never touch Φ(x) directly, so
# group identity can still be linearly decodable from the learned features
# even when IRM/REx succeed. This penalty adds an explicit, cheap
# representation-invariance term (linear-kernel MMD: match each group's
# mean feature vector to the batch mean) to test whether that closes the
# gap, as a validation step before committing to a full retrain.
# ---------------------------------------------------------------------------

def mmd_feature_penalty(features: torch.Tensor, group_labels: torch.Tensor,
                         n_groups: int = 6) -> torch.Tensor:
    """
    Linear-kernel MMD^2 proxy: mean squared distance between each present
    group's mean feature vector and the batch's overall mean feature
    vector. Cheap (no kernel matrix), stable to train (no adversarial
    min-max), but only matches first moments — a full RBF-kernel MMD or
    adversarial (gradient-reversal) branch would be a stronger version if
    this cheap proxy shows the idea has merit.
    """
    global_mean = features.mean(dim=0)
    penalty = features.new_zeros(1)
    n_present = 0
    for g in range(n_groups):
        mask = group_labels == g
        if mask.sum() > 1:
            group_mean = features[mask].mean(dim=0)
            penalty = penalty + ((group_mean - global_mean) ** 2).sum()
            n_present += 1
    if n_present == 0:
        return features.sum() * 0.0
    return (penalty / n_present).squeeze()


# ---------------------------------------------------------------------------
# IFR module  (Algorithm 1, ICCV 2023)
# ---------------------------------------------------------------------------

class IFR(nn.Module):
    """
    Adapted INV-REG (Algorithm 1) for fair deepfake detection.

    Original paper: fair face recognition (identity classification, C identities).
    Our adaptation: fair deepfake detection (binary classification, 6 demographic groups).

    Adaptation changes vs the paper
    ──────────────────────────────────────────────────────────────────────────
    │                   │ Paper (face recog.)           │ Ours (deepfake)     │
    │ Lcls – Step 1     │ Supervised contrastive Eq.(5) │ BCE (no identity    │
    │                   │ operates on features Φ(x)     │ labels available)   │
    │ Partition level   │ Identity-level C×K            │ Group-level 6×K     │
    │ Linv – Step 1     │ REx (Eq. 3)               ✓  │ REx (Eq. 3)     ✓  │
    │ Linv – Step 2     │ IRMv1 (Eq. 2)             ✓  │ IRMv1 (Eq. 2)   ✓  │
    ──────────────────────────────────────────────────────────────────────────

    Partition is at demographic-group level: all images from the same group
    (0–5) are assigned to the same partition subset.  This is analogous to
    the paper's identity-level partition.
    """

    def __init__(
        self,
        lambda_irm: float = 0.05,
        lambda_rex: float = 0.05,
        n_partitions: int = 2,
        n_groups: int = 6,
        partition_steps: int = 5,
        partition_lr: float = 0.1,
        fixed_identity_partition: bool = False,
    ):
        super().__init__()
        self.lambda_irm = lambda_irm
        self.lambda_rex = lambda_rex
        self.n_partitions = n_partitions
        self.n_groups = n_groups
        self.partition_steps = partition_steps
        self.partition_lr = partition_lr
        # Ablation variant E (reviewer iX9n): skip Step 1 (learned worst-case
        # partition) entirely and use the identity mapping group g -> subset g
        # instead, i.e. treat the 6 predefined demographic groups directly as
        # IRM/REx environments. Requires n_partitions == n_groups. Isolates
        # whether the learned partition-discovery step earns its keep over
        # just using the fixed groups.
        self.fixed_identity_partition = fixed_identity_partition
        if fixed_identity_partition and n_partitions != n_groups:
            raise ValueError(
                f"fixed_identity_partition requires n_partitions == n_groups "
                f"(got n_partitions={n_partitions}, n_groups={n_groups})"
            )

    # ------------------------------------------------------------------
    # Step 1 — Partition Learning  (Algorithm 1, lines 6-7, Eq. 4)
    # ------------------------------------------------------------------
    def learn_partition(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        group_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Freeze Φ, f.  Gradient-ascend on group-level soft partition logits
        [n_groups, K] to find the worst-case partition P* that maximises
        REx — i.e. the partition across which the model is LEAST invariant.

        Returns a hard group→subset assignment [n_groups] in {0 .. K-1}.
        """
        K = self.n_partitions
        G = self.n_groups

        # Detach: model is frozen during partition learning
        out_d  = outputs.detach()
        lab_d  = labels.detach()
        grp_d  = group_labels.detach()

        # Group-level logits — random init breaks the symmetry that gives
        # zero gradient at uniform assignment
        g_logits = torch.randn(G, K, device=out_d.device) * 0.1
        g_logits = g_logits.detach().requires_grad_(True)
        opt = torch.optim.SGD([g_logits], lr=self.partition_lr)

        for _ in range(self.partition_steps):
            opt.zero_grad()

            group_P = torch.softmax(g_logits, dim=1)   # [G, K]

            losses = []
            for k in range(K):
                # Soft image weight = soft assignment of its group to subset k
                img_w = group_P[grp_d, k]              # [N]
                img_w = img_w / (img_w.sum() + 1e-8)
                bce_per_img = F.binary_cross_entropy(
                    out_d.clamp(1e-7, 1 - 1e-7), lab_d, reduction='none'
                )
                losses.append((bce_per_img * img_w).sum())

            # Maximise REx → gradient ASCENT → negate the loss
            (-rex_loss(losses, self.lambda_rex)).backward()
            opt.step()

        with torch.no_grad():
            hard = g_logits.argmax(dim=1)   # [G]
        return hard

    # ------------------------------------------------------------------
    # Step 2 — Feature Learning  (Algorithm 1, lines 10-11, Eq. 6)
    # ------------------------------------------------------------------
    def compute_irm_loss(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        group_labels: torch.Tensor,
        group_partition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Freeze P*.  Compute IRMv1 invariant loss across the K partition
        subsets using live (non-detached) outputs so gradients flow to Φ.
        """
        img_partition = group_partition[group_labels]   # [N]

        out_list, lab_list = [], []
        for k in range(self.n_partitions):
            mask = img_partition == k
            if mask.sum() > 0:
                out_list.append(outputs[mask])
                lab_list.append(labels[mask].float())

        if len(out_list) < 2:
            return outputs.sum() * 0.0   # degenerate — keeps grad_fn

        return irm_loss(out_list, lab_list, self.lambda_irm)

    # ------------------------------------------------------------------
    # Full inner loop  (Algorithm 1 lines 5-11)
    # ------------------------------------------------------------------
    def forward(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        group_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        One iteration of the Algorithm 1 inner loop:
            Step 1 — learn worst-case partition P*  (detached outputs, REx)
            Step 2 — compute IRMv1 loss under P*    (live outputs → Φ gets gradients)

        If fixed_identity_partition is set (ablation variant E), Step 1 is
        skipped and P* is fixed to the identity group->subset mapping.
        """
        if self.fixed_identity_partition:
            group_partition = torch.arange(self.n_groups, device=outputs.device)
        else:
            group_partition = self.learn_partition(outputs, labels, group_labels)  # Step 1
        return self.compute_irm_loss(outputs, labels, group_labels, group_partition)  # Step 2
