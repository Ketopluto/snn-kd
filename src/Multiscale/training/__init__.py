"""
Training modules for SNNs and knowledge distillation.
"""

from .trainer import Trainer, get_param_groups, build_scheduler, build_optimizer_and_scheduler
from .train_vanilla import VanillaSNNTrainer, train_vanilla_snn
from .train_distillation import DistillationTrainer, train_distillation, build_teacher
from .train_teacher import train_teacher

__all__ = [
    'Trainer',
    'get_param_groups',
    'build_scheduler',
    'build_optimizer_and_scheduler',
    'VanillaSNNTrainer',
    'DistillationTrainer',
    'train_vanilla_snn',
    'train_distillation',
    'build_teacher',
    'train_teacher'
]
