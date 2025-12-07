"""
Combined Knowledge Distillation Loss.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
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
        temperature: float = 2.0,
        alpha: float = 0.3,  # CE weight
        beta: float = 1.0,   # SAMD weight
        gamma: float = 1.0,  # NLD weight
        noise_lambda: float = 0.1,
        spatial_size: Tuple[int, int] = (7, 7)
    ):
        """
        Initialize combined KD loss.
        
        Args:
            num_classes: Number of output classes
            temperature: Temperature for distillation
            alpha: Weight for cross-entropy loss
            beta: Weight for SAMD loss
            gamma: Weight for NLD loss
            noise_lambda: Noise parameter for NLD
            spatial_size: Spatial size for SAMD alignment
        """
        super().__init__()
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Cross-entropy loss
        self.ce_loss = nn.CrossEntropyLoss()
        
        # SAMD loss
        self.samd_loss = SAMDLoss(
            temperature=temperature,
            spatial_size=spatial_size
        )
        
        # NLD loss
        self.nld_loss = NLDLoss(
            temperature=temperature,
            noise_lambda=noise_lambda
        )
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        teacher_features: torch.Tensor,
        student_spikes: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined distillation loss.
        
        Args:
            student_logits: Student output logits (B, num_classes)
            teacher_logits: Teacher output logits (B, num_classes)
            teacher_features: Teacher intermediate features
            student_spikes: Student spike activation maps
            labels: Ground truth labels (B,)
            
        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict contains individual losses
        """
        # Cross-entropy loss with ground truth
        ce = self.ce_loss(student_logits, labels)
        
        # SAMD loss (feature-level distillation)
        samd = self.samd_loss(teacher_features, student_spikes)
        
        # NLD loss (logits-level distillation)
        nld = self.nld_loss(teacher_logits, student_logits)
        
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
