"""
Base Trainer class for SNN training.
"""

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from typing import Callable, Dict, Iterable, List, Optional, Any
import logging
from pathlib import Path

from utils.checkpoint import save_checkpoint

logger = logging.getLogger("KD_SNN")


def get_param_groups(
    named_params: Iterable,
    weight_decay: float,
    lr: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Split parameters into decay / no-decay groups. Norm weights, biases and
    scalar neuron parameters (e.g. PLIF tau) get no weight decay.

    Args:
        named_params: Iterable of (name, parameter)
        weight_decay: Weight decay for weight matrices / kernels
        lr: Optional learning rate for both groups

    Returns:
        Optimizer parameter groups
    """
    decay, no_decay = [], []
    for _, param in named_params:
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)

    groups = [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}
    ]
    if lr is not None:
        for group in groups:
            group['lr'] = lr
    return [g for g in groups if g['params']]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    steps_per_epoch: int,
    warmup_epochs: float = 0.0,
    warmup_start_lr: float = 0.0,
    eta_min: float = 0.0
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Per-iteration schedule: linear warmup from `warmup_start_lr`, then cosine
    decay to `eta_min`. Call `step()` after every optimizer step.

    Args:
        optimizer: Optimizer (each group keeps its own base learning rate)
        num_epochs: Total training epochs
        steps_per_epoch: Optimizer steps per epoch
        warmup_epochs: Warmup length in epochs (fractions allowed)
        warmup_start_lr: Learning rate at the start of warmup
        eta_min: Final learning rate

    Returns:
        LambdaLR scheduler
    """
    total_steps = max(1, num_epochs * steps_per_epoch)
    warmup_steps = int(warmup_epochs * steps_per_epoch)

    def make_lambda(base_lr: float) -> Callable[[int], float]:
        start = min(warmup_start_lr / base_lr, 1.0) if base_lr > 0 else 0.0
        floor = min(eta_min / base_lr, 1.0) if base_lr > 0 else 0.0

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return start + (1.0 - start) * step / warmup_steps
            progress = min((step - warmup_steps) / max(1, total_steps - warmup_steps), 1.0)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return lr_lambda

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, [make_lambda(group['lr']) for group in optimizer.param_groups]
    )


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: dict,
    steps_per_epoch: int,
    param_groups: Optional[List[Dict[str, Any]]] = None
):
    """
    Build AdamW and the warmup + cosine scheduler from the `training` config.

    Args:
        model: Model whose parameters are optimized (ignored if param_groups given)
        config: Full configuration dictionary
        steps_per_epoch: Optimizer steps per epoch (batches / accumulation steps)
        param_groups: Optional explicit parameter groups

    Returns:
        (optimizer, scheduler)
    """
    train_cfg = config['training']
    opt_cfg = train_cfg['optimizer']

    if param_groups is None:
        param_groups = get_param_groups(model.named_parameters(), opt_cfg['weight_decay'])

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=opt_cfg['lr'],
        weight_decay=opt_cfg['weight_decay'],
        betas=opt_cfg.get('betas', (0.9, 0.999))
    )

    warmup_cfg = train_cfg.get('warmup', {})
    scheduler = build_scheduler(
        optimizer,
        num_epochs=train_cfg['num_epochs'],
        steps_per_epoch=steps_per_epoch,
        warmup_epochs=warmup_cfg.get('epochs', 0),
        warmup_start_lr=warmup_cfg.get('start_lr', 0.0),
        eta_min=train_cfg.get('scheduler', {}).get('eta_min', 0.0)
    )
    return optimizer, scheduler


class Trainer:
    """
    Base trainer class with common training functionality.

    Subclasses implement `train_epoch`; `fit` runs the epoch loop with
    validation, checkpointing, early stopping and history logging.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        device: str = "cuda",
        mixed_precision: bool = True,
        gradient_clip_norm: float = 1.0,
        checkpoint_dir: str = "./checkpoints",
        accumulation_steps: int = 1,
        config: Optional[dict] = None
    ):
        """
        Initialize trainer.

        Args:
            model: Neural network model
            optimizer: Optimizer
            scheduler: Per-iteration learning rate scheduler (stepped with the optimizer)
            device: Device for training
            mixed_precision: Whether to use mixed precision (CUDA only)
            gradient_clip_norm: Gradient clipping norm
            checkpoint_dir: Directory to save checkpoints
            accumulation_steps: Gradient accumulation steps
            config: Configuration dictionary (saved into checkpoints)
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision and str(device).startswith('cuda')
        self.gradient_clip_norm = gradient_clip_norm
        self.accumulation_steps = max(1, accumulation_steps)
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler (a no-op when disabled)
        self.scaler = GradScaler('cuda', enabled=self.mixed_precision)

        # Training state
        self.current_epoch = 0
        self.best_acc = 0.0
        self.global_step = 0
        self.early_stopping_counter = 0
        self.history: Dict[str, List[float]] = {
            'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []
        }
        self.writer = None

    def autocast(self):
        """Autocast context for the configured precision."""
        device_type = 'cuda' if self.mixed_precision else 'cpu'
        return autocast(device_type, enabled=self.mixed_precision)

    def prepare_batch(self, videos: torch.Tensor, labels: torch.Tensor):
        """Move a batch to the device and reorder (B, T, C, H, W) -> (B, C, T, H, W)."""
        videos = videos.to(self.device, non_blocking=True).permute(0, 2, 1, 3, 4)
        labels = labels.to(self.device, non_blocking=True)
        return videos, labels

    def backward_step(self, loss: torch.Tensor, batch_idx: int, num_batches: int) -> None:
        """
        Backpropagate one micro-batch and step the optimizer (and the per-iteration
        scheduler) every `accumulation_steps` batches and at the end of the epoch.
        """
        self.scaler.scale(loss / self.accumulation_steps).backward()

        if (batch_idx + 1) % self.accumulation_steps == 0 or batch_idx + 1 == num_batches:
            self.clip_gradients()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler is not None:
                self.scheduler.step()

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
            Dictionary of training metrics (must include 'loss' and 'acc_top1')
        """
        raise NotImplementedError("Subclass must implement train_epoch")

    def validate(
        self,
        val_loader: DataLoader,
        model: Optional[nn.Module] = None,
        desc: str = "Validation"
    ) -> Dict[str, float]:
        """
        Validate a model (default: the trained model) with sample-weighted metrics.

        Args:
            val_loader: Validation data loader
            model: Optional model to evaluate instead of self.model
            desc: Progress bar label

        Returns:
            Dictionary of validation metrics
        """
        model = self.model if model is None else model
        model.eval()
        total_loss, correct1, correct5, total = 0.0, 0.0, 0.0, 0

        pbar = tqdm(val_loader, desc=desc,
                    ncols=100, leave=True, position=0,
                    miniters=10, mininterval=2.0)

        with torch.no_grad():
            for videos, labels in pbar:
                videos, labels = self.prepare_batch(videos, labels)

                with self.autocast():
                    outputs = model(videos)
                loss = F.cross_entropy(outputs.float(), labels, reduction='sum')

                acc = self.compute_accuracy(outputs, labels, topk=(1, 5))
                batch_size = labels.size(0)
                total_loss += loss.item()
                correct1 += acc['top1'] * batch_size / 100.0
                correct5 += acc['top5'] * batch_size / 100.0
                total += batch_size

                pbar.set_postfix({'acc1': f"{acc['top1']:.2f}%"})

        total = max(total, 1)
        metrics = {
            'loss': total_loss / total,
            'acc_top1': correct1 / total * 100.0,
            'acc_top5': correct5 / total * 100.0
        }

        logger.info(
            f"{desc} - "
            f"Loss: {metrics['loss']:.4f}, "
            f"Acc@1: {metrics['acc_top1']:.2f}%, "
            f"Acc@5: {metrics['acc_top5']:.2f}%"
        )

        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_freq: int = 5,
        early_stopping_patience: int = 15,
        min_delta: float = 0.0
    ) -> float:
        """
        Run the training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            save_freq: Save a checkpoint every N epochs (plus every new best)
            early_stopping_patience: Epochs without improvement before stopping
            min_delta: Minimum Acc@1 gain (percentage points) to count as improvement

        Returns:
            Best validation Acc@1
        """
        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)

            # Validate
            val_metrics = self.validate(val_loader)

            # Check if best model
            is_best = val_metrics['acc_top1'] > self.best_acc + min_delta
            if is_best:
                self.best_acc = val_metrics['acc_top1']
                self.early_stopping_counter = 0
                logger.info(f"New best accuracy: {self.best_acc:.2f}%")
            else:
                self.early_stopping_counter += 1

            # History + TensorBoard
            lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['acc_top1'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['acc_top1'])
            self.history['lr'].append(lr)
            with open(self.checkpoint_dir / "history.json", 'w') as f:
                json.dump(self.history, f, indent=2)

            if self.writer is not None:
                self.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
                self.writer.add_scalar('Val/Acc@1', val_metrics['acc_top1'], epoch)
                self.writer.add_scalar('Val/Acc@5', val_metrics['acc_top5'], epoch)
                self.writer.add_scalar('LR', lr, epoch)

            # Save checkpoint (periodic snapshots; a new best only rewrites best_model.pth)
            if epoch % save_freq == 0:
                self.save_checkpoint(epoch, val_metrics, is_best=is_best)
            elif is_best:
                self.save_checkpoint(epoch, val_metrics, filename="best_model.pth")

            # Early stopping
            if self.early_stopping_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch} epochs")
                break

        logger.info(f"Best validation accuracy: {self.best_acc:.2f}%")
        if self.writer is not None:
            self.writer.close()
        return self.best_acc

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
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'best_acc': self.best_acc,
            'metrics': metrics,
            'config': self.config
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
            maxk = min(max(topk), outputs.size(1))
            batch_size = labels.size(0)

            _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
            pred = pred.t()
            correct = pred.eq(labels.view(1, -1).expand_as(pred))

            res = {}
            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
                res[f'top{k}'] = (correct_k / batch_size * 100.0).item()

            return res
