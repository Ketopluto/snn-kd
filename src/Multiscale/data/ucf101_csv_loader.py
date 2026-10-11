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
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        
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


class VideoTransform:
    """
    Wrapper to apply image transforms to each frame of a video tensor.
    Video shape: (T, C, H, W)
    """
    def __init__(self, transform):
        self.transform = transform
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video shape: (T, C, H, W)
        # Apply transform to each frame
        frames = []
        for t in range(video.shape[0]):
            frame = video[t]  # (C, H, W)
            frame = self.transform(frame)
            frames.append(frame)
        return torch.stack(frames)  # (T, C, H, W)


class VideoResize:
    """Resize each frame of a video to the given size."""
    def __init__(self, size):
        self.size = size
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video shape: (T, C, H, W)
        import torch.nn.functional as F
        # Resize expects (N, C, H, W)
        resized = F.interpolate(video, size=(self.size, self.size), mode='bilinear', align_corners=False)
        return resized


class VideoCenterCrop:
    """Center crop each frame of a video."""
    def __init__(self, size):
        self.size = size
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video shape: (T, C, H, W)
        T, C, H, W = video.shape
        crop_h, crop_w = self.size, self.size
        start_h = (H - crop_h) // 2
        start_w = (W - crop_w) // 2
        return video[:, :, start_h:start_h+crop_h, start_w:start_w+crop_w]


class VideoRandomCrop:
    """Random crop each frame of a video (same crop for all frames)."""
    def __init__(self, size):
        self.size = size
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video shape: (T, C, H, W)
        T, C, H, W = video.shape
        crop_h, crop_w = self.size, self.size
        start_h = torch.randint(0, max(1, H - crop_h + 1), (1,)).item()
        start_w = torch.randint(0, max(1, W - crop_w + 1), (1,)).item()
        return video[:, :, start_h:start_h+crop_h, start_w:start_w+crop_w]


class VideoRandomHorizontalFlip:
    """Random horizontal flip for video (same for all frames)."""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            return video.flip(dims=[3])  # Flip W dimension
        return video


class VideoNormalize:
    """Normalize video frames."""
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video shape: (T, C, H, W)
        return (video - self.mean) / self.std


class VideoCompose:
    """Compose multiple video transforms."""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            video = t(video)
        return video


def get_ucf101_csv_transforms(config: dict) -> Tuple[Callable, Callable]:
    """
    Get UCF-101 data transformations from config.
    
    These transforms are designed for VIDEO tensors (T, C, H, W),
    applying spatial transforms consistently across all frames.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_transform, val_transform)
    """
    preproc = config['preprocessing']
    
    # Training transforms (applied to video tensors)
    train_transform = VideoCompose([
        VideoResize(preproc['resize']),
        VideoRandomCrop(preproc['crop_size']),
        VideoRandomHorizontalFlip(p=preproc['horizontal_flip_prob']),
        VideoNormalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ])
    
    # Validation transforms
    val_transform = VideoCompose([
        VideoResize(preproc['resize']),
        VideoCenterCrop(preproc['crop_size']),
        VideoNormalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ])
    
    return train_transform, val_transform

