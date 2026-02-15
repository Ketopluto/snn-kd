"""
Combined Knowledge Distillation Loss with 4-Phase Curriculum.

4-Phase Schedule for 200 epochs:
- Phase 1 (Epochs 1-30): Spike code formation - CE=1.0, SAMD=0.05, KD=0.0
- Phase 2 (Epochs 31-80): Temporal stabilization - CE=1.0, SAMD=0.20, KD=0.10
- Phase 3 (Epochs 81-140): KD integration - CE=1.0, SAMD=0.25, KD=0.25
- Phase 4 (Epochs 141-200): KD refinement - CE=1.0, SAMD=0.25, KD=0.35
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from .samd_loss import SAMDLoss
from .nld_loss import NLDLoss


class KnowledgeDistillationLoss(nn.Module):
    """
    Combined knowledge distillation loss with CE, SAMD, and NLD components.
    Implements 4-phase curriculum learning for SNN distillation.
    
    Total Loss: L = α·CE + β·SAMD + γ·KD
    where α, β, γ are phase-dependent.
    """
    
    # 4-Phase Curriculum for 200 epochs
    # Phase 1: Spike formation (no KD, minimal SAMD)
    # Phase 2: Temporal stabilization (gradual SAMD and KD introduction)
    # Phase 3: KD integration (balanced KD)
    # Phase 4: KD refinement (maximize KD benefit)
    PHASES = {
        1: {'epochs': (1, 30), 'ce': 1.0, 'samd': 0.05, 'kd': 0.0, 'name': 'Spike Formation'},
        2: {'epochs': (31, 80), 'ce': 1.0, 'samd': 0.20, 'kd': 0.10, 'name': 'Temporal Stabilization'},
        3: {'epochs': (81, 140), 'ce': 1.0, 'samd': 0.25, 'kd': 0.25, 'name': 'KD Integration'},
        4: {'epochs': (141, 200), 'ce': 1.0, 'samd': 0.25, 'kd': 0.35, 'name': 'KD Refinement'},
    }
    
    def __init__(
        self,
        num_classes: int,
        temperature: float = 4.0,  # T=4 as recommended (not ≤2)
        alpha: float = 1.0,   # CE weight (base, will be overridden by phase)
        beta: float = 0.25,   # SAMD weight (base, will be overridden by phase)
        gamma: float = 0.3,   # KD/NLD weight (base, will be overridden by phase)
        noise_lambda: float = 0.1,
        spatial_size: Tuple[int, int] = (7, 7),
        use_curriculum: bool = True,  # Enable 4-phase curriculum
        normalize_kd_by_spikes: bool = True,  # Normalize KD by spike activity
        spike_eps: float = 1e-6  # Epsilon for spike normalization
    ):
        """
        Initialize combined KD loss with 4-phase curriculum.
        
        Args:
            num_classes: Number of output classes
            temperature: Temperature for distillation (recommended: 4-5)
            alpha: Base weight for cross-entropy loss
            beta: Base weight for SAMD loss
            gamma: Base weight for KD/NLD loss
            noise_lambda: Noise parameter for NLD
            spatial_size: Spatial size for SAMD alignment
            use_curriculum: If True, use 4-phase curriculum weights
            normalize_kd_by_spikes: If True, divide KD loss by mean spike count
            spike_eps: Small constant for numerical stability in spike normalization
        """
        super().__init__()
        
        self.base_alpha = alpha
        self.base_beta = beta
        self.base_gamma = gamma
        self.use_curriculum = use_curriculum
        self.normalize_kd_by_spikes = normalize_kd_by_spikes
        self.spike_eps = spike_eps
        self.temperature = temperature
        
        # Cross-entropy loss
        self.ce_loss = nn.CrossEntropyLoss()
        
        # SAMD loss
        self.samd_loss = SAMDLoss(
            temperature=temperature,
            spatial_size=spatial_size
        )
        
        # NLD loss (KD component)
        self.nld_loss = NLDLoss(
            temperature=temperature,
            noise_lambda=noise_lambda
        )
        
        # Track current phase for logging
        self.current_phase = 1
        self.current_weights = {'ce': 1.0, 'samd': 0.05, 'kd': 0.0}
    
    def get_phase_weights(self, epoch: int) -> Tuple[int, Dict[str, float]]:
        """
        Get loss weights based on current epoch (4-phase curriculum).
        
        Args:
            epoch: Current training epoch
            
        Returns:
            Tuple of (phase_number, weights_dict)
        """
        if not self.use_curriculum:
            return 0, {'ce': self.base_alpha, 'samd': self.base_beta, 'kd': self.base_gamma}
        
        for phase_num, phase_info in self.PHASES.items():
            start, end = phase_info['epochs']
            if start <= epoch <= end:
                weights = {
                    'ce': phase_info['ce'],
                    'samd': phase_info['samd'],
                    'kd': phase_info['kd']
                }
                return phase_num, weights
        
        # After phase 4 (epoch > 200), continue with phase 4 weights
        return 4, {'ce': 1.0, 'samd': 0.25, 'kd': 0.35}
    
    def compute_kd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_spikes: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute KD loss with optional spike normalization.
        
        KD Loss = KL(softmax(teacher/T) || softmax(student/T)) * T^2
        If normalize_kd_by_spikes: KD Loss = KD Loss / (mean_spike_count + eps)
        
        Args:
            student_logits: Student output logits (B, num_classes)
            teacher_logits: Teacher output logits (B, num_classes)
            student_spikes: Student spike activations for normalization
            
        Returns:
            KD loss tensor
        """
        T = self.temperature
        
        # Cast to float32 to prevent float16 underflow in softmax/KLDivLoss
        # In float16, softmax can produce exact 0.0, then KLDivLoss computes
        # target * log(target) = 0 * log(0) = 0 * (-inf) = NaN
        teacher_logits_f32 = teacher_logits.float()
        student_logits_f32 = student_logits.float()
        
        # Soft targets from teacher
        teacher_soft = F.softmax(teacher_logits_f32 / T, dim=-1)
        teacher_soft = teacher_soft.clamp(min=1e-8)  # prevent 0 * log(0) = NaN
        student_log_soft = F.log_softmax(student_logits_f32 / T, dim=-1)
        
        # KL divergence loss (scaled by T^2 as per Hinton et al.)
        kd_loss = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean') * (T * T)
        
        # Spike normalization is disabled as it causes instability.
        # if self.normalize_kd_by_spikes and student_spikes is not None:
        #     # Mean spike count across all dimensions except batch
        #     mean_spike_count = student_spikes.float().mean()
        #     # IMPORTANT: Clamp to minimum 0.5 to prevent extreme amplification
        #     # When spike rate is low (e.g., 0.12), dividing creates 8x amplification
        #     # This causes a feedback loop: low spikes → high loss → instability → lower spikes
        #     mean_spike_count = torch.clamp(mean_spike_count, min=0.5)
        #     kd_loss = kd_loss / (mean_spike_count + self.spike_eps)
        
        return kd_loss
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        teacher_features: torch.Tensor,
        student_spikes: torch.Tensor,
        labels: torch.Tensor,
        epoch: int = 1,
        ce_only_mode: bool = False  # Deprecated, use curriculum instead
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined distillation loss with 3-phase curriculum.
        
        Args:
            student_logits: Student output logits (B, num_classes)
            teacher_logits: Teacher output logits (B, num_classes)
            teacher_features: Teacher intermediate features
            student_spikes: Student spike activation maps
            labels: Ground truth labels (B,)
            epoch: Current epoch for phase determination
            ce_only_mode: Deprecated, curriculum handles phases now
            
        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict contains individual losses
        """
        device = student_logits.device
        
        # Get phase-based weights
        phase_num, weights = self.get_phase_weights(epoch)
        self.current_phase = phase_num
        self.current_weights = weights
        
        alpha = weights['ce']
        beta = weights['samd']
        gamma = weights['kd']
        
        # ============= Cross-Entropy Loss =============
        if torch.isnan(student_logits).any() or torch.isinf(student_logits).any():
            print("WARNING: NaN/Inf in student_logits for CE loss")
            ce = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            clamped_logits = torch.clamp(student_logits, min=-100, max=100)
            ce = self.ce_loss(clamped_logits, labels)
            if torch.isnan(ce) or torch.isinf(ce):
                print("WARNING: NaN/Inf in CE loss output")
                ce = torch.tensor(0.0, device=device, requires_grad=True)
        
        # ============= SAMD Loss (Feature-level) =============
        if beta > 0:
            try:
                samd = self.samd_loss(teacher_features, student_spikes, epoch=epoch)
                if torch.isnan(samd) or torch.isinf(samd):
                    print("WARNING: NaN/Inf in SAMD loss")
                    samd = torch.tensor(0.0, device=device, requires_grad=True)
            except Exception as e:
                print(f"WARNING: SAMD loss failed with error: {e}")
                samd = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            samd = torch.tensor(0.0, device=device, requires_grad=True)
        
        # ============= KD Loss (Logits-level with spike normalization) =============
        if gamma > 0:
            try:
                kd = self.compute_kd_loss(student_logits, teacher_logits, student_spikes)
                if torch.isnan(kd) or torch.isinf(kd):
                    print("WARNING: NaN/Inf in KD loss")
                    kd = torch.tensor(0.0, device=device, requires_grad=True)
            except Exception as e:
                print(f"WARNING: KD loss failed with error: {e}")
                kd = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            kd = torch.tensor(0.0, device=device, requires_grad=True)
        
        # ============= Combined Loss =============
        total_loss = alpha * ce + beta * samd + gamma * kd
        
        # Final NaN check
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("WARNING: NaN/Inf in total_loss, using CE fallback")
            total_loss = ce if not torch.isnan(ce) else torch.tensor(0.0, device=device, requires_grad=True)
        
        # Loss dictionary for logging
        loss_dict = {
            'total': total_loss.item() if not torch.isnan(total_loss) else 0.0,
            'ce': ce.item() if not torch.isnan(ce) else 0.0,
            'samd': samd.item() if not torch.isnan(samd) else 0.0,
            'kd': kd.item() if not torch.isnan(kd) else 0.0,
            'nld': kd.item() if not torch.isnan(kd) else 0.0,  # Alias for backward compatibility
            'phase': phase_num,
            'weights': weights
        }
        
        return total_loss, loss_dict
    
    def get_phase_info(self, epoch: int) -> str:
        """Get human-readable phase info string."""
        phase_num, weights = self.get_phase_weights(epoch)
        if phase_num in self.PHASES:
            name = self.PHASES[phase_num]['name']
            return f"Phase {phase_num}: {name} (CE={weights['ce']}, SAMD={weights['samd']}, KD={weights['kd']})"
        return f"Phase {phase_num}: (CE={weights['ce']}, SAMD={weights['samd']}, KD={weights['kd']})"
