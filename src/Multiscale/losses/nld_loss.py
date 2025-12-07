"""
NLD (Noise-smoothed Logits Distillation) Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class NLDLoss(nn.Module):
    """
    Noise-smoothed Logits Distillation Loss.
    
    This loss adds Gaussian noise to student logits for smoothing, then applies
    KL divergence between teacher and smoothed student distributions.
    """
    
    def __init__(
        self,
        temperature: float = 2.0,
        noise_lambda: float = 0.1,
        noise_std: Optional[float] = None
    ):
        """
        Initialize NLD Loss.
        
        Args:
            temperature: Temperature for softening distributions
            noise_lambda: Noise scaling parameter
            noise_std: Standard deviation of Gaussian noise (if None, uses noise_lambda)
        """
        super().__init__()
        self.temperature = temperature
        self.noise_lambda = noise_lambda
        self.noise_std = noise_std if noise_std is not None else noise_lambda
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def add_noise(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Add Gaussian noise to logits for smoothing.
        
        Args:
            logits: Student logits tensor (B, num_classes)
            
        Returns:
            Noisy logits
        """
        if self.training:
            noise = torch.randn_like(logits) * self.noise_std
            noisy_logits = logits + noise
        else:
            noisy_logits = logits
        
        return noisy_logits
    
    def forward(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute NLD loss.
        
        Args:
            teacher_logits: Teacher output logits (B, num_classes)
            student_logits: Student output logits (B, num_classes)
            
        Returns:
            NLD loss value
        """
        # Add noise to student logits
        noisy_student_logits = self.add_noise(student_logits)
        
        # Apply temperature scaling
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        student_soft = F.log_softmax(noisy_student_logits / self.temperature, dim=1)
        
        # Compute KL divergence
        loss = self.kl_div(student_soft, teacher_soft)
        
        # Scale by temperature squared
        loss = loss * (self.temperature ** 2)
        
        return loss
