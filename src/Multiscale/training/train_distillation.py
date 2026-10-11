"""
Knowledge Distillation Training Script (MViT Teacher → SNN Student).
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

from models import SNNStudent, MViTTeacher
from models.snn_student_large import snn_student_small, snn_student_medium, snn_student_large
from losses import KnowledgeDistillationLoss
from data import get_ucf101_csv_loaders, get_ucf101_csv_transforms, get_kinetics_loaders, get_kinetics_transforms
from utils import set_seed, setup_logger, get_tensorboard_writer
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


class DistillationTrainer(Trainer):
    """
    Trainer for knowledge distillation from MViT to SNN.
    """
    
    def __init__(
        self,
        config: dict,
        teacher: nn.Module,
        **kwargs
    ):
        """
        Initialize distillation trainer.
        
        Args:
            config: Configuration dictionary
            teacher: Teacher model
            **kwargs: Additional arguments for base Trainer
        """
        super().__init__(**kwargs)
        self.config = config
        self.teacher = teacher.to(self.device)
        self.teacher.eval()  # Teacher is always in eval mode
        
        # Gradient accumulation
        self.accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
        
        # Distillation loss with 3-phase curriculum
        self.criterion = KnowledgeDistillationLoss(
            num_classes=config['dataset']['num_classes'],
            temperature=config['distillation'].get('temperature', 4.0),  # T=4 recommended
            alpha=config['distillation']['loss_weights'].get('ce', 1.0),
            beta=config['distillation']['loss_weights'].get('samd', 0.25),
            gamma=config['distillation']['loss_weights'].get('kd', config['distillation']['loss_weights'].get('nld', 0.3)),
            noise_lambda=config['distillation'].get('noise_lambda', 0.1),
            use_curriculum=config['distillation'].get('use_curriculum', True),
            normalize_kd_by_spikes=config['distillation'].get('normalize_kd_by_spikes', True)
        )
        
        # TensorBoard writer
        self.writer = get_tensorboard_writer(
            config['logging']['log_dir'],
            comment="_distillation"
        )
        
        # Early stopping (disabled before epoch 50)
        self.early_stopping_patience = config['training'].get('early_stopping', {}).get('patience', 25)
        self.early_stopping_counter = 0
        self.min_delta = config['training'].get('early_stopping', {}).get('min_delta', 0.001)
        self.min_epochs_before_stopping = config['training'].get('min_epochs_before_stopping', 50)
        
        # Spike rate tracking
        self.epoch_spike_rates = []
    
    def train_epoch(self, train_loader: DataLoader, epoch: int, ce_only_mode: bool = False) -> Dict[str, float]:
        """
        Train for one epoch with knowledge distillation.
        
        Supports 3-stage curriculum:
        - Stage 1 (epochs 1-5): SAMD cap=20
        - Stage 2 (epochs 6-N): SAMD cap ramps to 60
        - Stage 3 (ce_only_mode=True): CE-only fine-tuning
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            ce_only_mode: If True, use only CE loss (Stage 3)
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.teacher.eval()
        
        # Get phase info from curriculum
        phase_info = self.criterion.get_phase_info(epoch)
        
        running_total_loss = 0.0
        running_ce_loss = 0.0
        running_samd_loss = 0.0
        running_kd_loss = 0.0
        running_acc_top1 = 0.0
        running_acc_top5 = 0.0
        running_spike_rate = 0.0
        valid_batches = 0
        skipped_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} {phase_info[:30]}",
                    ncols=120, leave=True, position=0,
                    miniters=10, mininterval=2.0)
        
        for batch_idx, (videos, labels) in enumerate(pbar):
            # Wrap entire batch in try-except - skip ANY batch that causes issues
            try:
                videos = videos.to(self.device)
                labels = labels.to(self.device)
                
                # Rearrange from (B, T, C, H, W) to (B, C, T, H, W)
                videos = videos.permute(0, 2, 1, 3, 4)
                
                # Zero gradients at the start of accumulation
                if batch_idx % self.accumulation_steps == 0:
                    self.optimizer.zero_grad()
                
                # Mixed precision training
                if self.mixed_precision:
                    with autocast('cuda'):
                        # DEBUG: Print video shape for first batch
                        if batch_idx == 0:
                            print(f"DEBUG: videos.shape = {videos.shape}, expected (B, 3, 16, 224, 224)")
                        
                        # Teacher forward pass (no gradients)
                        with torch.no_grad():
                            teacher_logits = self.teacher(videos)
                            teacher_features = self.teacher.get_intermediate_features()
                        
                        # Student forward pass
                        student_logits = self.model(videos)
                        spike_maps = self.model.get_spike_maps()
                        student_spikes = spike_maps.get('stage5', spike_maps.get('conv3', student_logits))
                        
                        # Check for NaN/Inf - skip if detected
                        if torch.isnan(student_logits).any() or torch.isinf(student_logits).any():
                            self.optimizer.zero_grad(set_to_none=True)
                            # Reset SNN neuron states to clear corrupted membrane potentials
                            from spikingjelly.activation_based import functional
                            functional.reset_net(self.model)
                            self.scaler.update()
                            loss_dict = {'total': 0.0, 'ce': 0.0, 'samd': 0.0, 'kd': 0.0, 'nld': 0.0}
                            skipped_batches += 1
                            continue
                        
                        # Compute distillation loss
                        total_loss, loss_dict = self.criterion(
                            student_logits=student_logits,
                            teacher_logits=teacher_logits,
                            teacher_features=teacher_features,
                            student_spikes=student_spikes,
                            labels=labels,
                            epoch=epoch,
                            ce_only_mode=ce_only_mode
                        )
                        
                        # Skip if loss is NaN/Inf
                        if torch.isnan(total_loss) or torch.isinf(total_loss):
                            self.optimizer.zero_grad(set_to_none=True)
                            from spikingjelly.activation_based import functional
                            functional.reset_net(self.model)
                            self.scaler.update()
                            loss_dict = {'total': 0.0, 'ce': 0.0, 'samd': 0.0, 'kd': 0.0, 'nld': 0.0}
                            skipped_batches += 1
                            continue
                        
                        total_loss = total_loss / self.accumulation_steps
                    
                    self.scaler.scale(total_loss).backward()
                    
                    # Step optimizer every accumulation_steps
                    if (batch_idx + 1) % self.accumulation_steps == 0:
                        # Unscale first to register inf check
                        self.scaler.unscale_(self.optimizer)
                        
                        # Check for NaN gradients
                        has_nan_grad = any(
                            p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                            for p in self.model.parameters()
                        )
                        
                        if has_nan_grad:
                            # IMPORTANT: After unscale_(), we MUST call scaler.update() 
                            # before the next batch, otherwise unscale_() will fail
                            self.optimizer.zero_grad(set_to_none=True)
                            self.scaler.update()  # Reset scaler state even without step()
                            skipped_batches += 1
                            continue
                        else:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                else:
                    # Non-mixed precision (also inside try block)
                    with torch.no_grad():
                        teacher_logits = self.teacher(videos)
                        teacher_features = self.teacher.get_intermediate_features()
                    
                    student_logits = self.model(videos)
                    spike_maps = self.model.get_spike_maps()
                    student_spikes = spike_maps.get('stage5', spike_maps.get('conv3', student_logits))
                    
                    # Skip if NaN
                    if torch.isnan(student_logits).any() or torch.isinf(student_logits).any():
                        self.optimizer.zero_grad()
                        loss_dict = {'total': 0.0, 'ce': 0.0, 'samd': 0.0, 'kd': 0.0, 'nld': 0.0}
                        continue
                    
                    total_loss, loss_dict = self.criterion(
                        student_logits=student_logits,
                        teacher_logits=teacher_logits,
                        teacher_features=teacher_features,
                        student_spikes=student_spikes,
                        labels=labels,
                        epoch=epoch,
                        ce_only_mode=ce_only_mode
                    )
                    
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        self.optimizer.zero_grad()
                        loss_dict = {'total': 0.0, 'ce': 0.0, 'samd': 0.0, 'kd': 0.0, 'nld': 0.0}
                        continue
                    
                    total_loss = total_loss / self.accumulation_steps
                    total_loss.backward()
                    
                    if (batch_idx + 1) % self.accumulation_steps == 0:
                        self.clip_gradients()
                        self.optimizer.step()
                
                # Compute accuracy
                acc = self.compute_accuracy(student_logits, labels, topk=(1, 5))
                
                # Compute mean spike rate for this batch
                batch_spike_rate = student_spikes.float().mean().item() * 100  # as percentage
                
                # Update metrics
                running_total_loss += loss_dict['total']
                running_ce_loss += loss_dict['ce']
                running_samd_loss += loss_dict['samd']
                running_kd_loss += loss_dict.get('kd', loss_dict.get('nld', 0.0))
                running_acc_top1 += acc['top1']
                running_acc_top5 += acc['top5']
                running_spike_rate += batch_spike_rate
                valid_batches += 1
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{loss_dict['total']:.3f}",
                    'ce': f"{loss_dict['ce']:.2f}",
                    'samd': f"{loss_dict['samd']:.2f}",
                    'kd': f"{loss_dict.get('kd', 0):.2f}",
                    'acc': f"{acc['top1']:.1f}%",
                    'spk': f"{batch_spike_rate:.1f}%"
                })
                
                # TensorBoard logging
                if batch_idx % self.config['logging']['log_freq'] == 0:
                    self.writer.add_scalar('Train/Total_Loss', loss_dict['total'], self.global_step)
                    self.writer.add_scalar('Train/CE_Loss', loss_dict['ce'], self.global_step)
                    self.writer.add_scalar('Train/SAMD_Loss', loss_dict['samd'], self.global_step)
                    self.writer.add_scalar('Train/KD_Loss', loss_dict.get('kd', 0), self.global_step)
                    self.writer.add_scalar('Train/Acc@1', acc['top1'], self.global_step)
                    self.writer.add_scalar('Train/Spike_Rate', batch_spike_rate, self.global_step)
                
                self.global_step += 1
                
            except Exception as e:
                # Skip ANY batch that causes an exception - just continue training
                skipped_batches += 1
                if skipped_batches % 10 == 1:
                    print(f"SKIPPING batch {batch_idx} due to exception: {e}")
                self.optimizer.zero_grad(set_to_none=True)
                # Reset SNN neuron states after exception
                from spikingjelly.activation_based import functional
                functional.reset_net(self.model)
                # Only call scaler.update() if scale() was called this iteration
                if self.mixed_precision and self.scaler._scale is not None:
                    try:
                        self.scaler.update()
                    except Exception:
                        pass  # Scaler wasn't used this iteration, nothing to update
                continue
        
        # Epoch metrics
        if valid_batches == 0:
            logger.warning(f"Epoch {epoch}: All batches skipped! Check for numerical issues.")
            metrics = {
                'total_loss': float('nan'), 'ce_loss': float('nan'),
                'samd_loss': float('nan'), 'nld_loss': float('nan'),
                'acc_top1': 0.0, 'acc_top5': 0.0
            }
        else:
            metrics = {
                'total_loss': running_total_loss / valid_batches,
                'ce_loss': running_ce_loss / valid_batches,
                'samd_loss': running_samd_loss / valid_batches,
                'kd_loss': running_kd_loss / valid_batches,
                'acc_top1': running_acc_top1 / valid_batches,
                'acc_top5': running_acc_top5 / valid_batches,
                'spike_rate': running_spike_rate / valid_batches
            }
            self.epoch_spike_rates.append(metrics['spike_rate'])
        
        if skipped_batches > 0:
            logger.warning(f"Epoch {epoch}: Skipped {skipped_batches}/{len(train_loader)} batches due to NaN/Inf")
        
        # Log mandatory metrics: Top-1 Acc, Mean spike rate, CE loss, KD loss
        logger.info(
            f"Epoch {epoch} [{phase_info}] - "
            f"Acc@1: {metrics['acc_top1']:.2f}%, "
            f"Spike: {metrics.get('spike_rate', 0):.2f}%, "
            f"CE: {metrics['ce_loss']:.3f}, "
            f"KD: {metrics.get('kd_loss', 0):.3f}, "
            f"SAMD: {metrics['samd_loss']:.3f}"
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
        running_acc_top1 = 0.0
        running_acc_top5 = 0.0
        valid_batches = 0
        
        pbar = tqdm(val_loader, desc="Validation",
                    ncols=100, leave=True, position=0,
                    miniters=10, mininterval=2.0)
        
        with torch.no_grad():
            for videos, labels in pbar:
                try:
                    videos = videos.to(self.device)
                    labels = labels.to(self.device)
                    
                    # Rearrange dimensions
                    videos = videos.permute(0, 2, 1, 3, 4)
                    
                    outputs = self.model(videos)
                    acc = self.compute_accuracy(outputs, labels, topk=(1, 5))
                    
                    running_acc_top1 += acc['top1']
                    running_acc_top5 += acc['top5']
                    valid_batches += 1
                    
                    pbar.set_postfix({'acc1': f"{acc['top1']:.2f}%"})
                except Exception as e:
                    print(f"Validation batch error: {e}")
                    continue
        
        # Validation metrics
        if valid_batches == 0:
            logger.warning("Validation: All batches failed!")
            metrics = {'acc_top1': 0.0, 'acc_top5': 0.0}
        else:
            metrics = {
                'acc_top1': running_acc_top1 / valid_batches,
                'acc_top5': running_acc_top5 / valid_batches
            }
        
        logger.info(
            f"Validation - "
            f"Acc@1: {metrics['acc_top1']:.2f}%, "
            f"Acc@5: {metrics['acc_top5']:.2f}%"
        )
        
        return metrics


def train_distillation(config_path: str, dataset: str = "ucf101"):
    """
    Main training function for knowledge distillation.
    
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
    log_file = Path(config['logging']['log_dir']) / "distillation_training.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logger(log_file=str(log_file))
    
    logger.info(f"Training Knowledge Distillation on {dataset.upper()}")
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
    
    # Create teacher model
    teacher = MViTTeacher(
        num_classes=config['dataset']['num_classes'],
        pretrained=True,
        freeze=config['model']['teacher']['freeze']
    )
    
    logger.info(f"Loaded MViT Teacher with {teacher.get_num_parameters():,} parameters")
    
    # Create student model (supports both small and large architectures)
    student = create_model(config)
    
    logger.info(f"Created SNN Student with {student.get_num_parameters():,} parameters")
    
    # Optimizer (only for student)
    optimizer = torch.optim.AdamW(
        student.parameters(),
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
    
    # Determine checkpoint directory from config or use log_dir parent
    base_dir = Path(config['logging']['log_dir']).parent
    checkpoint_dir = config.get('checkpoint_dir', str(base_dir / f"checkpoints/distilled_{dataset}"))
    
    # Create trainer
    trainer = DistillationTrainer(
        config=config,
        teacher=teacher,
        model=student,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=config['training']['mixed_precision'],
        gradient_clip_norm=config['training']['gradient_clip_norm'],
        checkpoint_dir=checkpoint_dir
    )
    
    # Training loop
    logger.info("Starting distillation training with 4-Phase Curriculum...")
    
    # 4-Phase Curriculum for 200 epochs
    num_epochs = config['training']['num_epochs']
    min_epochs = config['training'].get('min_epochs_before_stopping', 200)
    final_epoch = num_epochs
    
    logger.info(f"4-Phase Curriculum ({num_epochs} epochs):")
    logger.info(f"  Phase 1 (Epochs 1-30): Spike Formation - CE=1.0, SAMD=0.05, KD=0.0")
    logger.info(f"  Phase 2 (Epochs 31-80): Temporal Stabilization - CE=1.0, SAMD=0.20, KD=0.10")
    logger.info(f"  Phase 3 (Epochs 81-140): KD Integration - CE=1.0, SAMD=0.25, KD=0.25")
    logger.info(f"  Phase 4 (Epochs 141-200): KD Refinement - CE=1.0, SAMD=0.25, KD=0.35")
    logger.info(f"  No early stopping before epoch {min_epochs}")
    
    for epoch in range(1, num_epochs + 1):
        # Log phase transition
        if epoch == 1:
            logger.info("=== Entering Phase 1: Spike Formation ===")
        elif epoch == 31:
            logger.info("=== Entering Phase 2: Temporal Stabilization ===")
        elif epoch == 81:
            logger.info("=== Entering Phase 3: KD Integration ===")
        elif epoch == 141:
            logger.info("=== Entering Phase 4: KD Refinement ===")
        
        # Train (curriculum is handled automatically by KnowledgeDistillationLoss)
        train_metrics = trainer.train_epoch(train_loader, epoch)
        
        # === BatchNorm Health Monitoring (research-grade) ===
        # Check for corrupted running statistics — a sign of data normalization bugs
        bn_healthy = True
        for name, module in trainer.model.named_modules():
            if isinstance(module, nn.BatchNorm3d) and module.running_mean is not None:
                mean_abs_max = module.running_mean.abs().max().item()
                var_max = module.running_var.max().item()
                if mean_abs_max > 100 or var_max > 10000:
                    logger.error(
                        f"CRITICAL: BatchNorm '{name}' has corrupted stats! "
                        f"running_mean max: {mean_abs_max:.1f}, running_var max: {var_max:.1f}. "
                        f"This indicates a data normalization bug (e.g., pixels not in [0,1]). "
                        f"Halting training."
                    )
                    bn_healthy = False
                    break
        if not bn_healthy:
            trainer.save_checkpoint(epoch, train_metrics, is_best=False)
            raise RuntimeError(
                "Training halted: BatchNorm running statistics are corrupted. "
                "Check that input data is properly normalized to [0,1] range."
            )
        if epoch % 10 == 0:  # Log BN stats every 10 epochs
            for name, module in trainer.model.named_modules():
                if isinstance(module, nn.BatchNorm3d) and module.running_mean is not None:
                    logger.info(
                        f"BN '{name}': mean=[{module.running_mean.min():.4f}, {module.running_mean.max():.4f}], "
                        f"var=[{module.running_var.min():.4f}, {module.running_var.max():.4f}]"
                    )
                    break  # Only log first BN layer
        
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
            # Only increment early stopping counter after min_epochs
            if epoch >= min_epochs:
                trainer.early_stopping_counter += 1
        
        # Save checkpoint: every save_freq, best model, and final epoch
        save_checkpoint = (
            epoch % config['training']['save_freq'] == 0 or 
            is_best or 
            epoch == final_epoch or
            epoch == num_epochs
        )
        if save_checkpoint:
            trainer.save_checkpoint(epoch, val_metrics, is_best=is_best)
            if epoch == final_epoch:
                logger.info(f"Saved final epoch {epoch} model")
        
        # Early stopping (only after min_epochs)
        if epoch >= min_epochs and trainer.early_stopping_counter >= trainer.early_stopping_patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            # Save final model before stopping
            trainer.save_checkpoint(epoch, val_metrics, is_best=False)
            break
        
        # Log to TensorBoard: mandatory metrics
        trainer.writer.add_scalar('Val/Acc@1', val_metrics['acc_top1'], epoch)
        trainer.writer.add_scalar('Val/Acc@5', val_metrics['acc_top5'], epoch)
        trainer.writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        trainer.writer.add_scalar('Train/Spike_Rate_Epoch', train_metrics.get('spike_rate', 0), epoch)
        trainer.writer.add_scalar('Train/CE_Loss_Epoch', train_metrics['ce_loss'], epoch)
        trainer.writer.add_scalar('Train/KD_Loss_Epoch', train_metrics.get('kd_loss', 0), epoch)
    
    logger.info("=" * 60)
    logger.info("Distillation training completed!")
    logger.info(f"Best validation accuracy: {trainer.best_acc:.2f}%")
    if trainer.epoch_spike_rates:
        logger.info(f"Final mean spike rate: {trainer.epoch_spike_rates[-1]:.2f}%")
    logger.info("=" * 60)
    trainer.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with Knowledge Distillation")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'kinetics400'], help="Dataset name")
    
    args = parser.parse_args()
    train_distillation(args.config, args.dataset)
