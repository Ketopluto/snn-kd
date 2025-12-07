"""
Training modules for SNNs and knowledge distillation.
"""

from .trainer import Trainer
from .train_vanilla import VanillaSNNTrainer, train_vanilla_snn
from .train_distillation import DistillationTrainer, train_distillation

__all__ = [
    'Trainer',
    'VanillaSNNTrainer',
    'DistillationTrainer',
    'train_vanilla_snn',
    'train_distillation'
]
