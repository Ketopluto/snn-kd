"""
Base Trainer class for SNN training.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from typing import Dict, Optional, Any
import logging
from pathlib import Path

from utils.checkpoint import save_checkpoint

logger = logging.getLogger("KD_SNN")


class Trainer:
    """
    Base trainer class with common training functionality.
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        device: str = "cuda",
        mixed_precision: bool = True,
        gradient_clip_norm: float = 1.0,
        checkpoint_dir: str = "./checkpoints"
    ):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device for training
            mixed_precision: Whether to use mixed precision
            gradient_clip_norm: Gradient clipping norm
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision
        self.gradient_clip_norm = gradient_clip_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Mixed precision scaler
        self.scaler = GradScaler() if mixed_precision else None
        
        # Training state
        self.current_epoch = 0
        self.best_acc = 0.0
        self.global_step = 0
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary of training metrics
        """
        raise NotImplementedError("Subclass must implement train_epoch")
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        raise NotImplementedError("Subclass must implement validate")
    
    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        filename: Optional[str] = None
    ) -> None:
        """
        Save training checkpoint.
        
        Args:
            epoch: Current epoch
            metrics: Current metrics
            is_best: Whether this is the best model
            filename: Optional custom filename
        """
        if filename is None:
            filename = f"checkpoint_epoch_{epoch}.pth"
        
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_acc': self.best_acc,
            'metrics': metrics
        }
        
        save_checkpoint(
            state,
            str(self.checkpoint_dir),
            filename,
            is_best=is_best
        )
    
    def clip_gradients(self) -> None:
        """
        Clip gradients by norm.
        """
        if self.gradient_clip_norm > 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip_norm
            )
    
    def compute_accuracy(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        topk: tuple = (1, 5)
    ) -> Dict[str, float]:
        """
        Compute top-k accuracy.
        
        Args:
            outputs: Model outputs (B, num_classes)
            labels: Ground truth labels (B,)
            topk: Tuple of k values
            
        Returns:
            Dictionary with top-k accuracies
        """
        with torch.no_grad():
            maxk = max(topk)
            batch_size = labels.size(0)
            
            _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
            pred = pred.t()
            correct = pred.eq(labels.view(1, -1).expand_as(pred))
            
            res = {}
            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
                res[f'top{k}'] = (correct_k / batch_size * 100.0).item()
            
            return res
