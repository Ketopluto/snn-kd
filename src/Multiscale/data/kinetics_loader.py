"""
Kinetics-400 Dataset Loader.
"""

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import Kinetics
from torchvision.transforms import Compose
import torchvision.transforms as transforms
from typing import Tuple, Optional
import logging

logger = logging.getLogger("KD_SNN")


def get_kinetics_loaders(
    root: str,
    batch_size: int = 4,
    num_workers: int = 8,
    frames_per_clip: int = 16,
    step_between_clips: int = 1,
    frame_rate: Optional[int] = None,
    train_transform: Optional[Compose] = None,
    val_transform: Optional[Compose] = None,
    pin_memory: bool = True,
    num_classes: int = 400
) -> Tuple[DataLoader, DataLoader]:
    """
    Get Kinetics-400 train and validation data loaders.
    
    Args:
        root: Path to Kinetics-400 dataset root
        batch_size: Batch size
        num_workers: Number of data loading workers
        frames_per_clip: Number of frames to sample per clip
        step_between_clips: Step between clips
        frame_rate: Frame rate for video loading
        train_transform: Training transformations
        val_transform: Validation transformations
        pin_memory: Whether to pin memory
        num_classes: Number of classes (400 for Kinetics-400)
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    try:
        # Training dataset
        train_dataset = Kinetics(
            root=root,
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            frame_rate=frame_rate,
            split='train',
            transform=train_transform,
            num_classes=str(num_classes),
            output_format="TCHW"
        )
        
        logger.info(f"Loaded Kinetics-{num_classes} training set: {len(train_dataset)} samples")
        
        # Validation dataset
        val_dataset = Kinetics(
            root=root,
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            frame_rate=frame_rate,
            split='val',
            transform=val_transform,
            num_classes=str(num_classes),
            output_format="TCHW"
        )
        
        logger.info(f"Loaded Kinetics-{num_classes} validation set: {len(val_dataset)} samples")
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        return train_loader, val_loader
    
    except Exception as e:
        logger.error(f"Error loading Kinetics dataset: {str(e)}")
        raise


def get_kinetics_transforms(config: dict) -> Tuple[Compose, Compose]:
    """
    Get Kinetics-400 data transformations from config.
    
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
