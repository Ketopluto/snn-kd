"""
Combined Knowledge Distillation Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from .samd_loss import SAMDLoss
from .nld_loss import NLDLoss


class KnowledgeDistillationLoss(nn.Module):
    """
    Combined knowledge distillation loss with CE, SAMD, and NLD components.

    Total Loss: L = α·CE + β·SAMD + γ·NLD
    """

    def __init__(
        self,
        num_classes: int,
        temperature: float = 4.0,
        alpha: float = 1.0,  # CE weight
        beta: float = 1.0,   # SAMD weight
        gamma: float = 1.0,  # NLD weight
        noise_lambda: float = 0.1,
        label_smoothing: float = 0.0,
        samd_temperature: float = 1.0
    ):
        """
        Initialize combined KD loss.

        Args:
            num_classes: Number of output classes
            temperature: Temperature for logit distillation
            alpha: Weight for cross-entropy loss
            beta: Weight for SAMD loss
            gamma: Weight for NLD loss
            noise_lambda: Noise parameter for NLD
            label_smoothing: Label smoothing for the cross-entropy term
            samd_temperature: Softmax temperature over standardised activation maps
        """
        super().__init__()

        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        # SAMD loss
        self.samd_loss = SAMDLoss(temperature=samd_temperature)

        # NLD loss
        self.nld_loss = NLDLoss(
            temperature=temperature,
            noise_lambda=noise_lambda
        )

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        teacher_features: Optional[torch.Tensor],
        student_features: Optional[Dict[str, torch.Tensor]],
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined distillation loss.

        Args:
            student_logits: Student output logits (B, num_classes)
            teacher_logits: Teacher output logits (B, num_classes)
            teacher_features: Teacher intermediate features (B, C, T, H, W)
            student_features: Student stage features {name: (B, C, T, H, W)};
                SAMD is skipped when empty or None
            labels: Class indices (B,) or soft targets (B, num_classes) from mixup

        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict contains individual losses
        """
        # Cross-entropy loss with ground truth
        ce = F.cross_entropy(student_logits, labels, label_smoothing=self.label_smoothing)

        # SAMD loss (feature-level distillation)
        if self.beta > 0 and student_features and teacher_features is not None:
            samd = self.samd_loss(teacher_features, student_features)
        else:
            samd = ce.new_zeros(())

        # NLD loss (logits-level distillation)
        if self.gamma > 0:
            nld = self.nld_loss(teacher_logits.float(), student_logits.float())
        else:
            nld = ce.new_zeros(())

        # Combined loss
        total_loss = self.alpha * ce + self.beta * samd + self.gamma * nld

        # Loss dictionary for logging
        loss_dict = {
            'total': total_loss.item(),
            'ce': ce.item(),
            'samd': samd.item(),
            'nld': nld.item()
        }

        return total_loss, loss_dict
