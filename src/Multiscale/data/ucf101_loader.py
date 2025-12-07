"""
UCF-101 Dataset Loader.
"""

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import UCF101
from torchvision.transforms import Compose
import torchvision.transforms as transforms
from typing import Tuple, Optional
import logging

logger = logging.getLogger("KD_SNN")


def get_ucf101_loaders(
    root: str,
    annotation_path: str,
    batch_size: int = 8,
    num_workers: int = 8,
    frames_per_clip: int = 16,
    step_between_clips: int = 1,
    frame_rate: Optional[int] = None,
    train_transform: Optional[Compose] = None,
    val_transform: Optional[Compose] = None,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Get UCF-101 train and test data loaders.
    
    Args:
        root: Path to UCF-101 dataset root
        annotation_path: Path to train/test split annotations
        batch_size: Batch size
        num_workers: Number of data loading workers
        frames_per_clip: Number of frames to sample per clip
        step_between_clips: Step between clips
        frame_rate: Frame rate for video loading
        train_transform: Training transformations
        val_transform: Validation transformations
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    try:
        # Training dataset
        train_dataset = UCF101(
            root=root,
            annotation_path=annotation_path,
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            frame_rate=frame_rate,
            train=True,
            transform=train_transform,
            output_format="TCHW"  # (T, C, H, W)
        )
        
        logger.info(f"Loaded UCF-101 training set: {len(train_dataset)} samples")
        
        # Test dataset
        test_dataset = UCF101(
            root=root,
            annotation_path=annotation_path,
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            frame_rate=frame_rate,
            train=False,
            transform=val_transform,
            output_format="TCHW"
        )
        
        logger.info(f"Loaded UCF-101 test set: {len(test_dataset)} samples")
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        return train_loader, test_loader
    
    except Exception as e:
        logger.error(f"Error loading UCF-101 dataset: {str(e)}")
        raise


def get_ucf101_transforms(config: dict) -> Tuple[Compose, Compose]:
    """
    Get UCF-101 data transformations from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_transform, val_transform)
    """
    preproc = config['preprocessing']
    
    # Training transforms
    train_transform = Compose([
        transforms.Resize(preproc['resize']),
        transforms.RandomCrop(preproc['crop_size']),
        transforms.RandomHorizontalFlip(p=preproc['horizontal_flip_prob']),
        transforms.ColorJitter(
            brightness=preproc['color_jitter']['brightness'],
            contrast=preproc['color_jitter']['contrast'],
            saturation=preproc['color_jitter']['saturation'],
            hue=preproc['color_jitter']['hue']
        ),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ])
    
    # Validation transforms
    val_transform = Compose([
        transforms.Resize(preproc['resize']),
        transforms.CenterCrop(preproc['crop_size']),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ])
    
    return train_transform, val_transform
