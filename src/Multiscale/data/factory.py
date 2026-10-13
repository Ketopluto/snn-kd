"""
Build data loaders from a configuration dictionary.
"""

from typing import Optional, Tuple
from torch.utils.data import DataLoader

from .ucf101_csv_loader import get_ucf101_csv_loaders, get_ucf101_csv_transforms
from .kinetics_loader import get_kinetics_loaders, get_kinetics_transforms


def build_dataloaders(
    config: dict,
    dataset: str = "ucf101",
    batch_size: Optional[int] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation loaders for a dataset.

    Args:
        config: Configuration dictionary
        dataset: 'ucf101' or 'kinetics400'
        batch_size: Override for config['training']['batch_size']

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_cfg = config['training']
    batch_size = batch_size or train_cfg['batch_size']

    if dataset.lower() == 'ucf101':
        train_transform, val_transform = get_ucf101_csv_transforms(config)
        return get_ucf101_csv_loaders(
            root=config['dataset']['root'],
            batch_size=batch_size,
            num_workers=train_cfg['num_workers'],
            frames_per_clip=config['dataset']['frames_per_clip'],
            train_transform=train_transform,
            val_transform=val_transform,
            pin_memory=train_cfg['pin_memory'],
            temporal_jitter=config['dataset'].get('temporal_jitter', True),
            val_batch_size=config.get('evaluation', {}).get('batch_size', batch_size)
        )

    train_transform, val_transform = get_kinetics_transforms(config)
    return get_kinetics_loaders(
        root=config['dataset']['root'],
        batch_size=batch_size,
        num_workers=train_cfg['num_workers'],
        frames_per_clip=config['dataset']['frames_per_clip'],
        train_transform=train_transform,
        val_transform=val_transform,
        pin_memory=train_cfg['pin_memory']
    )
