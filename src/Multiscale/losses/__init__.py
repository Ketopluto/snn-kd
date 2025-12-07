"""
Loss modules for knowledge distillation.
"""

from .samd_loss import SAMDLoss
from .nld_loss import NLDLoss
from .kd_loss import KnowledgeDistillationLoss

__all__ = [
    'SAMDLoss',
    'NLDLoss',
    'KnowledgeDistillationLoss'
]
