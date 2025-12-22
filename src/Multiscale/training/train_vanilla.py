"""
Vanilla SNN Training Script (Baseline without Knowledge Distillation).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast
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

from models import SNNStudent
from models.snn_student_large import snn_student_small, snn_student_medium, snn_student_large
from data import get_ucf101_csv_loaders, get_ucf101_csv_transforms, get_kinetics_loaders, get_kinetics_transforms
from utils import set_seed, setup_logger, get_tensorboard_writer, auto_configure_training
from training.trainer import Trainer

logger = logging.getLogger("KD_SNN")


def create_model(config: dict) -> nn.Module:
    """Create SNN model based on config settings."""
    use_large = config.get('use_large_model', False)
    model_cfg = config['model']['student']
    num_classes = config['dataset']['num_classes']
    
    if use_large:
        arch = model_cfg.get('architecture', 'snn_student_medium')
        if arch == 'snn_student_small':
            model = snn_student_small(
                num_classes=num_classes,
                timesteps=model_cfg['timesteps'],
                tau=model_cfg.get('tau', 2.0),
                v_threshold=model_cfg.get('v_threshold', 1.0),
                surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
                alpha=model_cfg.get('alpha', 2.0),
                dropout=model_cfg.get('dropout', 0.3)
            )
        elif arch == 'snn_student_large':
            model = snn_student_large(
                num_classes=num_classes,
                timesteps=model_cfg['timesteps'],
                tau=model_cfg.get('tau', 2.0),
                v_threshold=model_cfg.get('v_threshold', 1.0),
                surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
                alpha=model_cfg.get('alpha', 2.0),
                dropout=model_cfg.get('dropout', 0.3)
            )
        else:  # snn_student_medium (default)
            model = snn_student_medium(
                num_classes=num_classes,
                timesteps=model_cfg['timesteps'],
                tau=model_cfg.get('tau', 2.0),
                v_threshold=model_cfg.get('v_threshold', 1.0),
                surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
                alpha=model_cfg.get('alpha', 2.0),
                dropout=model_cfg.get('dropout', 0.3)
            )
    else:
        # Original small model
        model = SNNStudent(
            num_classes=num_classes,
            timesteps=model_cfg['timesteps'],
            tau=model_cfg.get('tau', 2.0),
            v_threshold=model_cfg.get('v_threshold', 1.0),
            v_reset=model_cfg.get('v_reset', 0.0),
            surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
            alpha=model_cfg.get('alpha', 2.0)
        )
    
    return model




class VanillaSNNTrainer(Trainer):
    """
    Trainer for vanilla SNN (baseline without distillation).
    """
    
    def __init__(self, config: dict, **kwargs):
        """
        Initialize vanilla SNN trainer.
        
        Args:
            config: Configuration dictionary
            **kwargs: Additional arguments for base Trainer
        """
        super().__init__(**kwargs)
        self.config = config
        self.criterion = nn.CrossEntropyLoss()
        
        # Gradient accumulation
        self.accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
        
        # TensorBoard writer
        self.writer = get_tensorboard_writer(
            config['logging']['log_dir'],
            comment="_vanilla_snn"
        )
        
        # Early stopping
        self.early_stopping_patience = config['training'].get('early_stopping', {}).get('patience', 15)
        self.early_stopping_counter = 0
        self.min_delta = config['training'].get('early_stopping', {}).get('min_delta', 0.001)
    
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
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", 
                    ncols=100, leave=True, position=0, 
                    miniters=10, mininterval=2.0)
        
        for batch_idx, (videos, labels) in enumerate(pbar):
            videos = videos.to(self.device)
            labels = labels.to(self.device)
            
            # Rearrange from (B, T, C, H, W) to (B, C, T, H, W) for model
            videos = videos.permute(0, 2, 1, 3, 4)
            
            # Zero gradients at the start of accumulation
            if batch_idx % self.accumulation_steps == 0:
                self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            if self.mixed_precision:
                with autocast('cuda'):
                    outputs = self.model(videos)
                    loss = self.criterion(outputs, labels)
                    loss = loss / self.accumulation_steps  # Scale loss for accumulation
                
                self.scaler.scale(loss).backward()
                
                # Step optimizer every accumulation_steps
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.clip_gradients()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            else:
                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)
                loss = loss / self.accumulation_steps  # Scale loss for accumulation
                loss.backward()
                
                # Step optimizer every accumulation_steps
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.clip_gradients()
                    self.optimizer.step()
            
            # Compute accuracy
            acc = self.compute_accuracy(outputs, labels, topk=(1, 5))
            
            # Update metrics
            running_loss += loss.item()
            running_acc_top1 += acc['top1']
            running_acc_top5 += acc['top5']
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc1': f"{acc['top1']:.2f}%",
                'acc5': f"{acc['top5']:.2f}%"
            })
            
            # TensorBoard logging
            if batch_idx % self.config['logging']['log_freq'] == 0:
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Train/Acc@1', acc['top1'], self.global_step)
                self.writer.add_scalar('Train/Acc@5', acc['top5'], self.global_step)
            
            self.global_step += 1
        
        # Epoch metrics
        num_batches = len(train_loader)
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
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        running_loss = 0.0
        running_acc_top1 = 0.0
        running_acc_top5 = 0.0
        
        pbar = tqdm(val_loader, desc="Validation", 
                    ncols=100, leave=True, position=0,
                    miniters=10, mininterval=2.0)
        
        with torch.no_grad():
            for videos, labels in pbar:
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                # Rearrange dimensions
                videos = videos.permute(0, 2, 1, 3, 4)
                
                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)
                
                acc = self.compute_accuracy(outputs, labels, topk=(1, 5))
                
                running_loss += loss.item()
                running_acc_top1 += acc['top1']
                running_acc_top5 += acc['top5']
                
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc1': f"{acc['top1']:.2f}%"
                })
        
        # Validation metrics
        num_batches = len(val_loader)
        metrics = {
            'loss': running_loss / num_batches,
            'acc_top1': running_acc_top1 / num_batches,
            'acc_top5': running_acc_top5 / num_batches
        }
        
        logger.info(
            f"Validation - "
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
    set_seed(config['seed'])
    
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
    if dataset.lower() == 'ucf101':
        train_transform, val_transform = get_ucf101_csv_transforms(config)
        train_loader, val_loader = get_ucf101_csv_loaders(
            root=config['dataset']['root'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            frames_per_clip=config['dataset']['frames_per_clip'],
            train_transform=train_transform,
            val_transform=val_transform,
            pin_memory=config['training']['pin_memory']
        )
    else:  # kinetics400
        train_transform, val_transform = get_kinetics_transforms(config)
        train_loader, val_loader = get_kinetics_loaders(
            root=config['dataset']['root'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            frames_per_clip=config['dataset']['frames_per_clip'],
            train_transform=train_transform,
            val_transform=val_transform,
            pin_memory=config['training']['pin_memory']
        )
    
    logger.info(f"Loaded {len(train_loader)} training batches, {len(val_loader)} validation batches")
    
    # Create model (supports both small and large architectures)
    model = create_model(config)
    
    logger.info(f"Created SNN Student with {model.get_num_parameters():,} parameters")

    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['optimizer']['lr'],
        weight_decay=config['training']['optimizer']['weight_decay'],
        betas=config['training']['optimizer']['betas']
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['num_epochs'],
        eta_min=config['training']['scheduler']['eta_min']
    )
    
    # Create trainer
    trainer = VanillaSNNTrainer(
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=config['training']['mixed_precision'],
        gradient_clip_norm=config['training']['gradient_clip_norm'],
        checkpoint_dir=f"./checkpoints/vanilla_{dataset}"
    )
    
    # Training loop
    logger.info("Starting training...")
    
    for epoch in range(1, config['training']['num_epochs'] + 1):
        # Train
        train_metrics = trainer.train_epoch(train_loader, epoch)
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        
        # Update scheduler
        scheduler.step()
        
        # Check if best model
        is_best = val_metrics['acc_top1'] > trainer.best_acc
        if is_best:
            trainer.best_acc = val_metrics['acc_top1']
            trainer.early_stopping_counter = 0
            logger.info(f"New best accuracy: {trainer.best_acc:.2f}%")
        else:
            trainer.early_stopping_counter += 1
        
        # Save checkpoint
        if epoch % config['training']['save_freq'] == 0 or is_best:
            trainer.save_checkpoint(epoch, val_metrics, is_best=is_best)
        
        # Early stopping
        if trainer.early_stopping_counter >= trainer.early_stopping_patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
        
        # Log to TensorBoard
        trainer.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
        trainer.writer.add_scalar('Val/Acc@1', val_metrics['acc_top1'], epoch)
        trainer.writer.add_scalar('Val/Acc@5', val_metrics['acc_top5'], epoch)
        trainer.writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
    
    logger.info("Training completed!")
    logger.info(f"Best validation accuracy: {trainer.best_acc:.2f}%")
    trainer.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Vanilla SNN (Baseline)")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101', 
                        choices=['ucf101', 'kinetics400'], help="Dataset name")
    
    args = parser.parse_args()
    train_vanilla_snn(args.config, args.dataset)
