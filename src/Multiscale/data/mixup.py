"""
Mixup / CutMix for video batches.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple


class VideoMixup:
    """
    Batch-level Mixup and CutMix for videos of shape (B, C, T, H, W).

    CutMix pastes the same spatial box into every frame so the pasted region
    stays temporally coherent. Returns soft targets (B, num_classes) when a batch
    is mixed and the original class indices otherwise.
    """

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        prob: float = 1.0,
        switch_prob: float = 0.5
    ):
        """
        Args:
            num_classes: Number of classes
            mixup_alpha: Beta distribution alpha for Mixup (0 disables)
            cutmix_alpha: Beta distribution alpha for CutMix (0 disables)
            prob: Probability of mixing a batch
            switch_prob: Probability of CutMix instead of Mixup when both are enabled
        """
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    @property
    def enabled(self) -> bool:
        return self.prob > 0 and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)

    def __call__(self, videos: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            videos: (B, C, T, H, W) batch
            labels: (B,) class indices

        Returns:
            (mixed videos, targets)
        """
        if not self.enabled or np.random.rand() > self.prob:
            return videos, labels

        use_cutmix = self.cutmix_alpha > 0 and (
            self.mixup_alpha <= 0 or np.random.rand() < self.switch_prob
        )
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = float(np.random.beta(alpha, alpha))
        perm = torch.randperm(videos.shape[0], device=videos.device)

        if use_cutmix:
            H, W = videos.shape[-2:]
            cut_ratio = math.sqrt(1.0 - lam)
            cut_h, cut_w = int(H * cut_ratio), int(W * cut_ratio)
            cy, cx = np.random.randint(H), np.random.randint(W)
            y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, H)
            x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, W)

            videos = videos.clone()
            videos[..., y1:y2, x1:x2] = videos[perm][..., y1:y2, x1:x2]
            # Correct lambda for the clipped box area
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (H * W)
        else:
            videos = lam * videos + (1.0 - lam) * videos[perm]

        targets = F.one_hot(labels, self.num_classes).float()
        targets = lam * targets + (1.0 - lam) * targets[perm]
        return videos, targets
