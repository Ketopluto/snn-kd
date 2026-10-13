"""
SAMD (Saliency-scaled Activation Map Distillation) Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Sequence, Tuple, Union


class SAMDLoss(nn.Module):
    """
    Saliency-scaled Activation Map Distillation Loss.

    Aligns where the teacher and the student concentrate activation energy in
    space and time. For a feature volume (B, C, T, H, W) the activation map is
    the channel mean of squared activations (attention transfer). Teacher and
    student maps are pooled to a common (T, H, W) grid and standardised per
    sample, so their very different scales do not matter, then turned into
    distributions with a softmax and compared with KL(teacher || student).

    Student features must keep their autograd graph; this loss is what trains
    the student backbone towards the teacher's saliency.
    """

    def __init__(self, temperature: float = 1.0):
        """
        Initialize SAMD Loss.

        Args:
            temperature: Softmax temperature over the standardised maps
        """
        super().__init__()
        self.temperature = temperature

    @staticmethod
    def activation_map(features: torch.Tensor) -> torch.Tensor:
        """
        Compute an activation map from a feature volume.

        Args:
            features: (B, C, T, H, W) features

        Returns:
            Activation map of shape (B, T, H, W)
        """
        if features.dim() != 5:
            raise ValueError(f"Expected (B, C, T, H, W) features, got shape {tuple(features.shape)}")
        return features.float().pow(2).mean(dim=1)

    def map_logits(self, activation_map: torch.Tensor, size: Tuple[int, int, int]) -> torch.Tensor:
        """
        Pool an activation map to `size` and standardise it into softmax logits.

        Args:
            activation_map: (B, T, H, W) map
            size: Target (T, H, W) grid

        Returns:
            Logits of shape (B, T*H*W)
        """
        pooled = F.adaptive_avg_pool3d(activation_map.unsqueeze(1), size).flatten(1)
        pooled = (pooled - pooled.mean(dim=1, keepdim=True)) / (pooled.std(dim=1, keepdim=True) + 1e-6)
        return pooled / self.temperature

    def forward(
        self,
        teacher_features: torch.Tensor,
        student_features: Union[torch.Tensor, Sequence[torch.Tensor], Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        """
        Compute SAMD loss.

        Args:
            teacher_features: Teacher features (B, C, T, H, W)
            student_features: One or more student feature volumes (B, C', T', H', W'),
                as a tensor, sequence, or dict (losses are averaged over them)

        Returns:
            SAMD loss value
        """
        if isinstance(student_features, torch.Tensor):
            student_features = [student_features]
        elif isinstance(student_features, dict):
            student_features = list(student_features.values())

        teacher_map = self.activation_map(teacher_features.detach())

        losses = []
        for features in student_features:
            student_map = self.activation_map(features)
            size = tuple(min(t, s) for t, s in zip(teacher_map.shape[1:], student_map.shape[1:]))

            teacher_log_p = F.log_softmax(self.map_logits(teacher_map, size), dim=1)
            student_log_p = F.log_softmax(self.map_logits(student_map, size), dim=1)

            # KL(Teacher || Student) - teacher is target
            loss = F.kl_div(student_log_p, teacher_log_p, reduction='batchmean', log_target=True)
            losses.append(loss * (self.temperature ** 2))

        return torch.stack(losses).mean()
