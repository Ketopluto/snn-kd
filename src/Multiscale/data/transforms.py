"""
Video transformation utilities.
"""

import torch
from torchvision import transforms
from torchvision.transforms import functional as F
from typing import List, Tuple


class VideoNormalize:
    """Normalize video frames."""
    
    def __init__(self, mean: List[float], std: List[float]):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1, 1)
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: (C, T, H, W) or (B, C, T, H, W)
        Returns:
            Normalized video
        """
        if video.dim() == 4:  # (C, T, H, W)
            mean = self.mean.squeeze(0)
            std = self.std.squeeze(0)
        else:  # (B, C, T, H, W)
            mean = self.mean
            std = self.std
        
        mean = mean.to(video.device)
        std = std.to(video.device)
        
        return (video - mean) / std


def get_train_transforms(
    resize: int = 256,
    crop_size: int = 224,
    mean: List[float] = [0.45, 0.45, 0.45],
    std: List[float] = [0.225, 0.225, 0.225],
    hflip_prob: float = 0.5,
    color_jitter: bool = True
) -> transforms.Compose:
    """
    Get training video transformations.
    
    Args:
        resize: Resize shorter side to this size
        crop_size: Size of random crop
        mean: Normalization mean
        std: Normalization std
        hflip_prob: Probability of horizontal flip
        color_jitter: Whether to apply color jitter
        
    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(resize),
    ]
    
    if color_jitter:
        transform_list.append(
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            )
        )
    
    transform_list.extend([
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(p=hflip_prob),
    ])
    
    return transforms.Compose(transform_list)


def get_val_transforms(
    resize: int = 256,
    crop_size: int = 224,
    mean: List[float] = [0.45, 0.45, 0.45],
    std: List[float] = [0.225, 0.225, 0.225]
) -> transforms.Compose:
    """
    Get validation video transformations.
    
    Args:
        resize: Resize shorter side
        crop_size: Size of center crop
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Composed transforms
    """
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(crop_size),
    ])
