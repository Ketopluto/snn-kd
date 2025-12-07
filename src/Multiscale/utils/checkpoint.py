"""
Checkpoint management for saving and loading model states.
"""

import torch
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger("KD_SNN")


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: str,
    filename: str,
    is_best: bool = False
) -> None:
    """
    Save training checkpoint.
    
    Args:
        state: Dictionary containing model_state_dict, optimizer_state_dict, etc.
        checkpoint_dir: Directory to save checkpoints
        filename: Checkpoint filename
        is_best: Whether this is the best model so far
    """
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    
    filepath = checkpoint_path / filename
    torch.save(state, filepath)
    logger.info(f"Checkpoint saved to {filepath}")
    
    if is_best:
        best_path = checkpoint_path / "best_model.pth"
        torch.save(state, best_path)
        logger.info(f"Best model updated at {best_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Load checkpoint and restore model, optimizer, and scheduler states.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load checkpoint to
        
    Returns:
        Dictionary with epoch, best_acc, and other metadata
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    logger.info(f"Checkpoint loaded successfully from epoch {checkpoint.get('epoch', 'unknown')}")
    
    return checkpoint
