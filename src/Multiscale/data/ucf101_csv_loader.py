"""
Custom UCF-101 Dataset Loader for CSV-based annotations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
from pathlib import Path
from typing import Tuple, Optional, Callable
import cv2
import numpy as np
import torchvision.transforms as transforms
import logging

logger = logging.getLogger("KD_SNN")


class UCF101CSV(Dataset):
    """
    UCF-101 dataset loader for CSV-based annotations.
    
    Expected structure:
        root/
        ├── train/
        │   ├── class1/
        │   │   ├── video1.avi
        │   │   └── video2.avi
        │   └── class2/
        ├── test/
        ├── val/
        ├── train.csv
        ├── test.csv
        └── val.csv
    
    CSV format: clip_name,clip_path,label
    """
    
    def __init__(
        self,
        root: str,
        split: str = 'train',
        frames_per_clip: int = 16,
        transform: Optional[Callable] = None
    ):
        """
        Initialize UCF-101 CSV dataset.
        
        Args:
            root: Root directory containing the dataset
            split: 'train', 'test', or 'val'
            frames_per_clip: Number of frames to sample per clip
            transform: Transformations to apply to frames
        """
        self.root = Path(root)
        self.split = split
        self.frames_per_clip = frames_per_clip
        self.transform = transform
        
        # Load CSV file
        csv_path = self.root / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        self.data = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(self.data)} samples from {csv_path}")
        
        # Create label mapping
        self.classes = sorted(self.data['label'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)
        
        logger.info(f"Found {self.num_classes} classes")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a video clip and its label.
        
        Args:
            idx: Index
            
        Returns:
            Tuple of (video_tensor, label)
            video_tensor shape: (T, C, H, W) where T = frames_per_clip
        """
        row = self.data.iloc[idx]
        video_path = str(self.root) + row['clip_path']
        label = self.class_to_idx[row['label']]
        
        # Load video frames
        frames = self._load_video(video_path)
        
        # Apply transforms
        if self.transform:
            frames = self.transform(frames)
        
        return frames, label
    
    def _load_video(self, video_path: str) -> torch.Tensor:
        """
        Load video frames using OpenCV.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tensor of shape (T, C, H, W)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.warning(f"Could not open video: {video_path}")
            # Return black frames as fallback
            return torch.zeros(self.frames_per_clip, 3, 224, 224)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frame indices uniformly
        if total_frames < self.frames_per_clip:
            # Repeat frames if video is too short
            indices = np.linspace(0, max(total_frames - 1, 0), self.frames_per_clip).astype(int)
        else:
            indices = np.linspace(0, total_frames - 1, self.frames_per_clip).astype(int)
        
        frames = []
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # Use last valid frame or black frame
                if frames:
                    frames.append(frames[-1])
                else:
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
        cap.release()
        
        # Convert to tensor: (T, H, W, C) -> (T, C, H, W)
        frames = np.stack(frames)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        
        return frames


def get_ucf101_csv_loaders(
    root: str,
    batch_size: int = 8,
    num_workers: int = 8,
    frames_per_clip: int = 16,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Get UCF-101 CSV train and test data loaders.
    
    Args:
        root: Path to UCF-101 dataset root
        batch_size: Batch size
        num_workers: Number of data loading workers
        frames_per_clip: Number of frames to sample per clip
        train_transform: Training transformations
        val_transform: Validation transformations
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    try:
        # Training dataset
        train_dataset = UCF101CSV(
            root=root,
            split='train',
            frames_per_clip=frames_per_clip,
            transform=train_transform
        )
        
        logger.info(f"Loaded UCF-101 CSV training set: {len(train_dataset)} samples")
        
        # Test dataset
        test_dataset = UCF101CSV(
            root=root,
            split='test',
            frames_per_clip=frames_per_clip,
            transform=val_transform
        )
        
        logger.info(f"Loaded UCF-101 CSV test set: {len(test_dataset)} samples")
        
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
        logger.error(f"Error loading UCF-101 CSV dataset: {str(e)}")
        raise


def get_ucf101_csv_transforms(config: dict) -> Tuple[Callable, Callable]:
    """
    Get UCF-101 data transformations from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_transform, val_transform)
    """
    preproc = config['preprocessing']
    
    # Training transforms
    train_transform = transforms.Compose([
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
    val_transform = transforms.Compose([
        transforms.Resize(preproc['resize']),
        transforms.CenterCrop(preproc['crop_size']),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ])
    
    return train_transform, val_transform
