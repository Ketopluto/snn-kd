"""
Utility functions for setting random seeds for reproducibility.
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Set random seeds for reproducibility across different libraries.

    Args:
        seed: Random seed value (default: 42)
        deterministic: Force deterministic cuDNN kernels. Bit-exact runs, but
            disables cuDNN autotuning, which makes 3D convolutions much slower.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    print(f"Random seed set to {seed} (deterministic={deterministic})")
