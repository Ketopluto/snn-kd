"""
Custom UCF-101 Dataset Loader for CSV-based annotations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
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

    Frames are returned as uint8 tensors so that ConvertImageDtype in the
    transforms scales them to [0, 1] before normalization.
    """

    def __init__(
        self,
        root: str,
        split: str = 'train',
        frames_per_clip: int = 16,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        temporal_jitter: bool = False
    ):
        """
        Initialize UCF-101 CSV dataset.

        Args:
            root: Root directory containing the dataset
            split: 'train', 'test', or 'val'
            frames_per_clip: Number of frames to sample per clip
            transform: Transformations to apply to frames
            class_to_idx: Label mapping to reuse (pass the training split's mapping
                so every split agrees on class indices)
            temporal_jitter: Sample a random frame within each temporal segment
                (training augmentation) instead of the segment centre
        """
        self.root = Path(root)
        self.split = split
        self.frames_per_clip = frames_per_clip
        self.transform = transform
        self.temporal_jitter = temporal_jitter

        # Load CSV file
        csv_path = self.root / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        self.data = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(self.data)} samples from {csv_path}")

        # Create label mapping
        if class_to_idx is None:
            classes = sorted(self.data['label'].unique())
            class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        unknown = set(self.data['label'].unique()) - set(class_to_idx)
        if unknown:
            raise ValueError(f"{csv_path} has labels missing from the class mapping: {sorted(unknown)[:5]}")

        self.class_to_idx = class_to_idx
        self.classes = sorted(class_to_idx, key=class_to_idx.get)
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

    def _sample_indices(self, total_frames: int) -> List[int]:
        """
        Segment-based sampling: split the video into frames_per_clip equal segments
        and take one frame from each (a random one when jittering, else the centre).
        Short videos repeat frames.
        """
        n = self.frames_per_clip
        segment = max(total_frames, 1) / n
        offsets = np.random.rand(n) if self.temporal_jitter else np.full(n, 0.5)
        indices = ((np.arange(n) + offsets) * segment).astype(int)
        return np.clip(indices, 0, max(total_frames - 1, 0)).tolist()

    def _blank_clip(self) -> torch.Tensor:
        return torch.zeros(self.frames_per_clip, 3, 240, 320, dtype=torch.uint8)

    def _load_video(self, video_path: str) -> torch.Tensor:
        """
        Load sampled video frames using OpenCV.

        Frames are decoded sequentially and only the sampled ones are kept, which is
        faster and more reliable than seeking (an AVI seek re-decodes from the
        previous keyframe).

        Args:
            video_path: Path to video file

        Returns:
            uint8 tensor of shape (T, C, H, W)
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.warning(f"Could not open video: {video_path}")
            # Return black frames as fallback
            return self._blank_clip()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames: Dict[int, np.ndarray] = {}
        if total_frames > 0:
            indices = self._sample_indices(total_frames)
            wanted = set(indices)
            for frame_idx in range(indices[-1] + 1):
                if not cap.grab():
                    break
                if frame_idx in wanted:
                    ok, frame = cap.retrieve()
                    if ok:
                        frames[frame_idx] = frame
        else:
            # Unknown frame count: decode everything, then sample
            all_frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                all_frames.append(frame)
            indices = self._sample_indices(len(all_frames))
            frames = {i: all_frames[i] for i in set(indices) if i < len(all_frames)}

        cap.release()

        if not frames:
            logger.warning(f"Could not decode frames from: {video_path}")
            return self._blank_clip()

        # Indices past the real end (frame counts can be overestimated) reuse the
        # last decoded frame
        clip = []
        previous = frames[min(frames)]
        for frame_idx in indices:
            previous = frames.get(frame_idx, previous)
            clip.append(previous)

        # BGR -> RGB, (T, H, W, C) -> (T, C, H, W)
        clip = np.stack(clip)[..., ::-1]
        return torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).contiguous()


def get_ucf101_csv_loaders(
    root: str,
    batch_size: int = 8,
    num_workers: int = 8,
    frames_per_clip: int = 16,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    pin_memory: bool = True,
    temporal_jitter: bool = True,
    val_batch_size: Optional[int] = None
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
        temporal_jitter: Random temporal sampling for the training split
        val_batch_size: Batch size for the test loader (default: batch_size)

    Returns:
        Tuple of (train_loader, test_loader)
    """
    try:
        # Training dataset
        train_dataset = UCF101CSV(
            root=root,
            split='train',
            frames_per_clip=frames_per_clip,
            transform=train_transform,
            temporal_jitter=temporal_jitter
        )

        logger.info(f"Loaded UCF-101 CSV training set: {len(train_dataset)} samples")

        # Test dataset (shares the training label mapping)
        test_dataset = UCF101CSV(
            root=root,
            split='test',
            frames_per_clip=frames_per_clip,
            transform=val_transform,
            class_to_idx=train_dataset.class_to_idx
        )

        logger.info(f"Loaded UCF-101 CSV test set: {len(test_dataset)} samples")

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            persistent_workers=num_workers > 0
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=val_batch_size or batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=num_workers > 0
        )

        return train_loader, test_loader

    except Exception as e:
        logger.error(f"Error loading UCF-101 CSV dataset: {str(e)}")
        raise


def get_ucf101_csv_transforms(config: dict) -> Tuple[Callable, Callable]:
    """
    Get UCF-101 data transformations from config.

    Transforms expect uint8 (T, C, H, W) clips and apply the same random
    parameters to every frame.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (train_transform, val_transform)
    """
    preproc = config['preprocessing']
    crop_size = preproc['crop_size']
    normalize = [
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(
            mean=preproc['mean'],
            std=preproc['std']
        )
    ]

    # Training transforms
    scale = preproc.get('random_resized_crop_scale')
    if scale:
        # Multi-scale cropping straight from the source frames
        train_list = [transforms.RandomResizedCrop(crop_size, scale=tuple(scale), antialias=True)]
    else:
        train_list = [
            transforms.Resize(preproc['resize'], antialias=True),
            transforms.RandomCrop(crop_size)
        ]

    train_list.append(transforms.RandomHorizontalFlip(p=preproc['horizontal_flip_prob']))

    jitter = preproc.get('color_jitter')
    if jitter:
        # On uint8 input, after cropping (fewer pixels to process)
        train_list.append(transforms.ColorJitter(
            brightness=jitter['brightness'],
            contrast=jitter['contrast'],
            saturation=jitter['saturation'],
            hue=jitter['hue']
        ))

    train_list.extend(normalize)

    if preproc.get('random_erasing', 0) > 0:
        # Same box in every frame; value 0 is the mean colour after normalization
        train_list.append(transforms.RandomErasing(p=preproc['random_erasing'], value=0))

    train_transform = transforms.Compose(train_list)

    # Validation transforms
    val_transform = transforms.Compose([
        transforms.Resize(preproc['resize'], antialias=True),
        transforms.CenterCrop(crop_size),
        *normalize
    ])

    return train_transform, val_transform
