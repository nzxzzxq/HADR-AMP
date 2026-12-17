import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyWeightedAsymmetricFocalLoss(nn.Module):
    """
    Smooth Uncertainty-Weighted Asymmetric Focal & Ranking Loss (UW-AFL).
    - Smooth asymmetric focusing (gamma_pos=0.25 < gamma_neg=1.25, no hard probability clipping
      so ROC-AUC and PR-AUC ranking across low-probability tails are strictly preserved).
    - Mild dampened positive reweighting for rare long-tail tasks.
    - Differentiable pairwise ranking regularization within mini-batches.
    - Learnable homoscedastic task uncertainty log-variance parameters s_t = log(sigma_t^2).
    """
    def __init__(self, num_tasks: int, pos_weights: torch.Tensor = None,
                 gamma_pos: float = 0.25, gamma_neg: float = 1.25,
                 rank_weight: float = 0.15,
                 use_uncertainty: bool = True, use_asymmetric_focal: bool = True):
        super().__init__()
        self.num_tasks = num_tasks
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.rank_weight = rank_weight
        self.use_uncertainty = use_uncertainty
        self.use_asymmetric_focal = use_asymmetric_focal

        if pos_weights is not None:
            self.register_buffer("pos_weights", pos_weights.float())
        else:
            self.register_buffer("pos_weights", torch.ones(num_tasks, dtype=torch.float32))

        self.log_vars = nn.Parameter(torch.zeros(num_tasks, dtype=torch.float32))

    def _compute_single_head_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.use_asymmetric_focal:
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            return bce.mean(dim=0)

        probs = torch.sigmoid(logits).clamp(min=1e-6, max=1.0 - 1e-6)
        log_pos = F.logsigmoid(logits)
        log_neg = F.logsigmoid(-logits)

        w_pos = torch.pow(1.0 - probs, self.gamma_pos) * self.pos_weights.unsqueeze(0)
        w_neg = torch.pow(probs, self.gamma_neg)

        cls_loss = (-targets * w_pos * log_pos - (1.0 - targets) * w_neg * log_neg).mean(dim=0)

        if self.rank_weight > 0.0:
            # Subsample up to 128 items for ultra-fast vectorized pairwise AUC margin loss
            B = min(logits.size(0), 128)
            lt = logits[:B]
            yt = targets[:B]
            diff = lt.unsqueeze(1) - lt.unsqueeze(0)  # (B, B, T)
            pair_mask = yt.unsqueeze(1) * (1.0 - yt.unsqueeze(0))
            rank_mat = F.softplus(0.8 - diff) * pair_mask
            rank_loss = rank_mat.sum(dim=(0, 1)) / pair_mask.sum(dim=(0, 1)).clamp(min=1.0)
            task_losses = cls_loss + self.rank_weight * rank_loss
        else:
            task_losses = cls_loss

        return task_losses

    def forward(self, logits, targets: torch.Tensor, aux_logits: torch.Tensor = None,
                moe_div_loss: torch.Tensor = None) -> torch.Tensor:
        task_losses = self._compute_single_head_loss(logits, targets)
        if aux_logits is not None:
            aux_losses = self._compute_single_head_loss(aux_logits, targets)
            task_losses = 0.75 * task_losses + 0.25 * aux_losses

        if self.use_uncertainty:
            precision = torch.exp(-self.log_vars).clamp(min=0.2, max=5.0)
            total_loss = torch.mean(precision * task_losses + 0.5 * self.log_vars)
        else:
            total_loss = torch.mean(task_losses)

        if moe_div_loss is not None:
            total_loss = total_loss + 0.02 * moe_div_loss

        return total_loss
