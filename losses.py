from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseHeatmapLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        focal_weight: float = 1.0,
        dice_weight: float = 0.25,
        l1_weight: float = 0.5,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.l1_weight = l1_weight

    @staticmethod
    def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        inter = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2.0 * inter + eps) / (union + eps)
        return 1.0 - dice.mean()

    def soft_focal_bce_with_logits(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Soft-target binary focal loss on logits.

        logits: raw logits
        target: float tensor in [0, 1]
        """
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        prob = torch.sigmoid(logits)

        pt = target * prob + (1.0 - target) * (1.0 - prob)
        alpha_t = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)
        focal_weight = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma)

        loss = focal_weight * bce
        return loss.mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred = torch.sigmoid(logits)

        focal = self.soft_focal_bce_with_logits(logits, target)
        l1 = F.l1_loss(pred, target)
        dice = self.soft_dice_loss(pred, target)

        total = (
            self.focal_weight * focal
            + self.l1_weight * l1
            + self.dice_weight * dice
        )

        return total, {
            "loss_total": float(total.detach().cpu()),
            "loss_focal": float(focal.detach().cpu()),
            "loss_l1": float(l1.detach().cpu()),
            "loss_dice": float(dice.detach().cpu()),
        }