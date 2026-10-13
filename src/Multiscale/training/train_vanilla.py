"""
Vanilla SNN Training Script (Baseline without Knowledge Distillation).
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_student
from data import build_dataloaders, VideoMixup
from utils import set_seed, setup_logger, get_tensorboard_writer
from training.trainer import Trainer, build_optimizer_and_scheduler

logger = logging.getLogger("KD_SNN")


def build_mixup(config: dict) -> VideoMixup:
    """Create Mixup/CutMix from the preprocessing config (disabled if alphas are 0)."""
    preproc = config['preprocessing']
    return VideoMixup(
        num_classes=config['dataset']['num_classes'],
        mixup_alpha=preproc.get('mixup_alpha', 0.0),
        cutmix_alpha=preproc.get('cutmix_alpha', 0.0),
        prob=preproc.get('mix_prob', 1.0)
    )


class VanillaSNNTrainer(Trainer):
    """
    Supervised trainer: cross-entropy with label smoothing and Mixup/CutMix.

    Used for the vanilla SNN baseline (no distillation) and for fine-tuning
    the teacher (training/train_teacher.py).
    """

    def __init__(self, config: dict, log_comment: str = "_vanilla_snn", **kwargs):
        """
        Initialize vanilla SNN trainer.

        Args:
            config: Configuration dictionary
            log_comment: TensorBoard run suffix
            **kwargs: Additional arguments for base Trainer
        """
        super().__init__(config=config, **kwargs)
        self.label_smoothing = config['training'].get('label_smoothing', 0.0)
        self.mixup = build_mixup(config)
        self.log_freq = config['logging']['log_freq']

        # TensorBoard writer
        self.writer = get_tensorboard_writer(
            config['logging']['log_dir'],
            comment=log_comment
        )

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        running_loss = 0.0
        running_acc_top1 = 0.0
        running_acc_top5 = 0.0
        num_batches = len(train_loader)
        self.optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]",
                    ncols=100, leave=True, position=0,
                    miniters=10, mininterval=2.0)

        for batch_idx, (videos, labels) in enumerate(pbar):
            videos, labels = self.prepare_batch(videos, labels)
            inputs, targets = self.mixup(videos, labels)

            with self.autocast():
                outputs = self.model(inputs)
            loss = F.cross_entropy(outputs.float(), targets, label_smoothing=self.label_smoothing)

            self.backward_step(loss, batch_idx, num_batches)

            # Compute accuracy (against the unmixed labels)
            acc = self.compute_accuracy(outputs, labels, topk=(1, 5))

            # Update metrics
            running_loss += loss.item()
            running_acc_top1 += acc['top1']
            running_acc_top5 += acc['top5']

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc1': f"{acc['top1']:.2f}%",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
            })

            # TensorBoard logging
            if batch_idx % self.log_freq == 0:
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/Acc@1', acc['top1'], self.global_step)
                self.writer.add_scalar('Train/Acc@5', acc['top5'], self.global_step)

            self.global_step += 1

        # Epoch metrics
        metrics = {
            'loss': running_loss / num_batches,
            'acc_top1': running_acc_top1 / num_batches,
            'acc_top5': running_acc_top5 / num_batches
        }

        logger.info(
            f"Epoch {epoch} Train - "
            f"Loss: {metrics['loss']:.4f}, "
            f"Acc@1: {metrics['acc_top1']:.2f}%, "
            f"Acc@5: {metrics['acc_top5']:.2f}%"
        )

        return metrics


def train_vanilla_snn(config_path: str, dataset: str = "ucf101"):
    """
    Main training function for vanilla SNN.

    Args:
        config_path: Path to configuration file
        dataset: Dataset name ('ucf101' or 'kinetics400')
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set random seed
    set_seed(config['seed'], deterministic=config.get('deterministic', False))

    # Setup logging
    log_file = Path(config['logging']['log_dir']) / "vanilla_snn_training.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logger(log_file=str(log_file))

    logger.info(f"Training Vanilla SNN on {dataset.upper()}")
    logger.info(f"Configuration: {config_path}")

    # Device
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Load dataset
    train_loader, val_loader = build_dataloaders(config, dataset)
    logger.info(f"Loaded {len(train_loader)} training batches, {len(val_loader)} validation batches")

    # Create model (supports both small and large architectures)
    model = build_student(config)
    logger.info(f"Created SNN Student with {model.get_num_parameters():,} parameters")

    # Optimizer + per-iteration warmup/cosine schedule
    train_cfg = config['training']
    accumulation_steps = train_cfg.get('gradient_accumulation_steps', 1)
    steps_per_epoch = -(-len(train_loader) // accumulation_steps)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, steps_per_epoch)

    # Create trainer
    trainer = VanillaSNNTrainer(
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=train_cfg['mixed_precision'],
        gradient_clip_norm=train_cfg['gradient_clip_norm'],
        accumulation_steps=accumulation_steps,
        checkpoint_dir=f"./checkpoints/vanilla_{dataset}"
    )

    # Training loop
    logger.info("Starting training...")
    early_cfg = train_cfg.get('early_stopping', {})
    trainer.fit(
        train_loader,
        val_loader,
        num_epochs=train_cfg['num_epochs'],
        save_freq=train_cfg['save_freq'],
        early_stopping_patience=early_cfg.get('patience', 15),
        min_delta=early_cfg.get('min_delta', 0.0)
    )
    logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Vanilla SNN (Baseline)")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'kinetics400'], help="Dataset name")

    args = parser.parse_args()
    train_vanilla_snn(args.config, args.dataset)
