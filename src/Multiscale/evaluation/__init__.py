"""
Evaluation modules for SNN comparison and visualization.
"""

from .metrics import (
    compute_accuracy,
    compute_spike_rate,
    compute_energy_consumption,
    compute_inference_latency,
    compute_model_size,
    compute_flops,
    generate_confusion_matrix
)
from .comparator import SNNComparator
from .visualizer import SNNVisualizer

__all__ = [
    'compute_accuracy',
    'compute_spike_rate',
    'compute_energy_consumption',
    'compute_inference_latency',
    'compute_model_size',
    'compute_flops',
    'generate_confusion_matrix',
    'SNNComparator',
    'SNNVisualizer'
]
