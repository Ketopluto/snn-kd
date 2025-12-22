"""
Model modules for knowledge distillation system.
"""

from .snn_student import SNNStudent
from .snn_student_large import (
    SNNStudentLarge, 
    snn_student_small,
    snn_student_medium,
    snn_student_large,
    SEWBlock3D,
    FeatureProjector
)
from .mvit_teacher import MViTTeacher
from .layers import LIFConv3D, SpikeResidualBlock, count_spikes, compute_spike_rate

__all__ = [
    # Original small model
    'SNNStudent',
    # New large models (SEW-ResNet3D)
    'SNNStudentLarge',
    'snn_student_small',
    'snn_student_medium', 
    'snn_student_large',
    'SEWBlock3D',
    'FeatureProjector',
    # Teacher
    'MViTTeacher',
    # Layers
    'LIFConv3D',
    'SpikeResidualBlock',
    'count_spikes',
    'compute_spike_rate'
]
