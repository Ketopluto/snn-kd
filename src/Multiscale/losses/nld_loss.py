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
        # Check for NaN/Inf in inputs and handle gracefully
        if torch.isnan(teacher_logits).any() or torch.isinf(teacher_logits).any():
            print("WARNING: NaN/Inf detected in teacher_logits, returning zero loss")
            return torch.tensor(0.0, device=teacher_logits.device, requires_grad=True)
        
        if torch.isnan(student_logits).any() or torch.isinf(student_logits).any():
            print("WARNING: NaN/Inf detected in student_logits, returning zero loss")
            return torch.tensor(0.0, device=student_logits.device, requires_grad=True)
        
        # Clamp logits to prevent extreme values that cause NaN in softmax
        teacher_logits = torch.clamp(teacher_logits, min=-100, max=100)
        student_logits = torch.clamp(student_logits, min=-100, max=100)
        
        # Add noise to student logits
        noisy_student_logits = self.add_noise(student_logits)
        
        # Cast to float32 to prevent float16 underflow in softmax/KLDivLoss
        # In float16, softmax can produce exact 0.0, then KLDivLoss computes
        # target * log(target) = 0 * log(0) = 0 * (-inf) = NaN
        teacher_logits_f32 = teacher_logits.float()
        noisy_student_f32 = noisy_student_logits.float()
        
        # Apply temperature scaling with numerical stability
        teacher_scaled = teacher_logits_f32 / self.temperature
        student_scaled = noisy_student_f32 / self.temperature
        
        # Use log_softmax for numerical stability
        teacher_soft = F.softmax(teacher_scaled, dim=1)
        student_soft = F.log_softmax(student_scaled, dim=1)
        
        # Add epsilon for numerical stability
        # Must be >= 6e-8 (smallest positive float16), using 1e-4 for safety
        eps = 1e-4
        teacher_soft = teacher_soft.clamp(min=eps)
        
        # Compute KL divergence
        loss = self.kl_div(student_soft, teacher_soft)
        
        # Check for NaN in loss
        if torch.isnan(loss) or torch.isinf(loss):
            print("WARNING: NaN/Inf in NLD loss computation, returning zero")
            return torch.tensor(0.0, device=loss.device, requires_grad=True)
        
        # Scale by temperature squared
        loss = loss * (self.temperature ** 2)
        
        return loss
