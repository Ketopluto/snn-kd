"""
Model modules for knowledge distillation system.
"""

from .snn_student import SNNStudent
from .mvit_teacher import MViTTeacher
from .layers import LIFConv3D, SpikeResidualBlock, count_spikes, compute_spike_rate

__all__ = [
    'SNNStudent',
    'MViTTeacher',
    'LIFConv3D',
    'SpikeResidualBlock',
    'count_spikes',
    'compute_spike_rate'
]
