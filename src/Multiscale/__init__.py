"""
Knowledge Distillation System: MViT → SNN
Main package initialization.
"""

from .models import SNNStudent, MViTTeacher
from .losses import KnowledgeDistillationLoss, SAMDLoss, NLDLoss
from .training import train_vanilla_snn, train_distillation
from .evaluation import SNNComparator, SNNVisualizer

__version__ = "1.0.0"
__author__ = "Sana"

__all__ = [
    'SNNStudent',
    'MViTTeacher',
    'KnowledgeDistillationLoss',
    'SAMDLoss',
    'NLDLoss',
    'train_vanilla_snn',
    'train_distillation',
    'SNNComparator',
    'SNNVisualizer'
]
