"""
Knowledge Distillation Training Script (MViT Teacher → SNN Student).
"""

import torch
import torch.nn as nn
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

from models import MViTTeacher, build_student
from losses import KnowledgeDistillationLoss
from data import build_dataloaders
from utils import set_seed, setup_logger, get_tensorboard_writer
from training.trainer import Trainer, build_optimizer_and_scheduler
from training.train_vanilla import build_mixup

logger = logging.getLogger("KD_SNN")


def build_teacher(config: dict) -> MViTTeacher:
    """
    Create the frozen MViT teacher, loading the fine-tuned checkpoint if configured.

    Raises:
        RuntimeError: If logit distillation is enabled but the teacher head was
            never trained on the target classes
    """
    teacher_cfg = config['model']['teacher']
    checkpoint = teacher_cfg.get('checkpoint')
    if checkpoint and not Path(checkpoint).exists():
        raise FileNotFoundError(
            f"Teacher checkpoint not found: {checkpoint}. Create it with "
            "python training/train_teacher.py --config <config>"
        )

    teacher = MViTTeacher(
        num_classes=config['dataset']['num_classes'],
        pretrained=True,
        freeze=True,
        feature_layer_idx=teacher_cfg.get('feature_layer', -2),
        checkpoint=checkpoint
    )

    if not teacher.head_is_trained and config['distillation']['loss_weights']['nld'] > 0:
        raise RuntimeError(
            "The MViT teacher's classification head is randomly initialised for "
            f"{config['dataset']['num_classes']} classes, so its logits carry no "
            "information. Fine-tune it first:\n"
            "    python training/train_teacher.py --config <config>\n"
            "and set model.teacher.checkpoint to checkpoints/teacher_<dataset>/best_model.pth. "
            "To distill features only, set distillation.loss_weights.nld to 0."
        )
    return teacher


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
        super().__init__(config=config, **kwargs)
        self.teacher = teacher.to(self.device)
        self.teacher.eval()  # Teacher is always in eval mode

        dist_cfg = config['distillation']

        # Distillation loss
        self.criterion = KnowledgeDistillationLoss(
            num_classes=config['dataset']['num_classes'],
            temperature=dist_cfg['temperature'],
            alpha=dist_cfg['loss_weights']['ce'],
            beta=dist_cfg['loss_weights']['samd'],
            gamma=dist_cfg['loss_weights']['nld'],
            noise_lambda=dist_cfg['noise_lambda'],
            label_smoothing=config['training'].get('label_smoothing', 0.0),
            samd_temperature=dist_cfg.get('samd_temperature', 1.0)
        )
        self.mixup = build_mixup(config)
        self.log_freq = config['logging']['log_freq']

        # Student stages aligned with the teacher's activation map (SAMD)
        self.kd_layers = dist_cfg.get('kd_layers', ['stage3', 'stage4'])
        self.use_features = self.criterion.beta > 0 and hasattr(self.model, 'forward_features')
        if self.criterion.beta > 0 and not self.use_features:
            logger.warning("Student does not expose forward_features(); SAMD feature distillation is disabled")

        # TensorBoard writer
        self.writer = get_tensorboard_writer(
            config['logging']['log_dir'],
            comment="_distillation"
        )

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch with knowledge distillation.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.teacher.eval()

        running = {'total': 0.0, 'ce': 0.0, 'samd': 0.0, 'nld': 0.0}
        running_acc_top1 = 0.0
        running_acc_top5 = 0.0
        num_batches = len(train_loader)
        self.optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Distillation]",
                    ncols=100, leave=True, position=0,
                    miniters=10, mininterval=2.0)

        for batch_idx, (videos, labels) in enumerate(pbar):
            videos, labels = self.prepare_batch(videos, labels)
            inputs, targets = self.mixup(videos, labels)

            with self.autocast():
                # Teacher forward pass (no gradients), on the same augmented clip
                with torch.no_grad():
                    teacher_logits = self.teacher(inputs)
                    teacher_features = self.teacher.get_intermediate_features() if self.use_features else None

                # Student forward pass
                if self.use_features:
                    student_logits, student_features = self.model.forward_features(inputs, self.kd_layers)
                else:
                    student_logits, student_features = self.model(inputs), None

            # Compute distillation loss (in float32)
            total_loss, loss_dict = self.criterion(
                student_logits=student_logits.float(),
                teacher_logits=teacher_logits,
                teacher_features=teacher_features,
                student_features=student_features,
                labels=targets
            )

            self.backward_step(total_loss, batch_idx, num_batches)

            # Compute accuracy (against the unmixed labels)
            acc = self.compute_accuracy(student_logits, labels, topk=(1, 5))

            # Update metrics
            for key in running:
                running[key] += loss_dict[key]
            running_acc_top1 += acc['top1']
            running_acc_top5 += acc['top5']

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['total']:.4f}",
                'ce': f"{loss_dict['ce']:.3f}",
                'samd': f"{loss_dict['samd']:.3f}",
                'nld': f"{loss_dict['nld']:.3f}",
                'acc1': f"{acc['top1']:.2f}%"
            })

            # TensorBoard logging
            if batch_idx % self.log_freq == 0:
                self.writer.add_scalar('Train/Total_Loss', loss_dict['total'], self.global_step)
                self.writer.add_scalar('Train/CE_Loss', loss_dict['ce'], self.global_step)
                self.writer.add_scalar('Train/SAMD_Loss', loss_dict['samd'], self.global_step)
                self.writer.add_scalar('Train/NLD_Loss', loss_dict['nld'], self.global_step)
                self.writer.add_scalar('Train/Acc@1', acc['top1'], self.global_step)
                self.writer.add_scalar('Train/Acc@5', acc['top5'], self.global_step)

            self.global_step += 1

        # Epoch metrics
        metrics = {
            'loss': running['total'] / num_batches,
            'ce_loss': running['ce'] / num_batches,
            'samd_loss': running['samd'] / num_batches,
            'nld_loss': running['nld'] / num_batches,
            'acc_top1': running_acc_top1 / num_batches,
            'acc_top5': running_acc_top5 / num_batches
        }

        logger.info(
            f"Epoch {epoch} Train - "
            f"Loss: {metrics['loss']:.4f} "
            f"(CE: {metrics['ce_loss']:.3f}, SAMD: {metrics['samd_loss']:.3f}, NLD: {metrics['nld_loss']:.3f}), "
            f"Acc@1: {metrics['acc_top1']:.2f}%, "
            f"Acc@5: {metrics['acc_top5']:.2f}%"
        )

        return metrics


def train_distillation(config_path: str, dataset: str = "ucf101", teacher_checkpoint: str = None):
    """
    Main training function for knowledge distillation.

    Args:
        config_path: Path to configuration file
        dataset: Dataset name ('ucf101' or 'kinetics400')
        teacher_checkpoint: Fine-tuned teacher checkpoint (overrides model.teacher.checkpoint)
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    if teacher_checkpoint:
        config['model']['teacher']['checkpoint'] = teacher_checkpoint

    # Set random seed
    set_seed(config['seed'], deterministic=config.get('deterministic', False))

    # Setup logging
    log_file = Path(config['logging']['log_dir']) / "distillation_training.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logger(log_file=str(log_file))

    logger.info(f"Training Knowledge Distillation on {dataset.upper()}")
    logger.info(f"Configuration: {config_path}")

    # Device
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Create teacher model (fails fast if its head was never fine-tuned)
    teacher = build_teacher(config)
    logger.info(f"Loaded MViT Teacher with {teacher.get_num_parameters():,} parameters")

    # Load dataset
    train_loader, val_loader = build_dataloaders(config, dataset)
    logger.info(f"Loaded {len(train_loader)} training batches, {len(val_loader)} validation batches")

    # Create student model (supports both small and large architectures)
    student = build_student(config)
    logger.info(f"Created SNN Student with {student.get_num_parameters():,} parameters")

    # Optimizer + per-iteration warmup/cosine schedule (only for student)
    train_cfg = config['training']
    accumulation_steps = train_cfg.get('gradient_accumulation_steps', 1)
    steps_per_epoch = -(-len(train_loader) // accumulation_steps)
    optimizer, scheduler = build_optimizer_and_scheduler(student, config, steps_per_epoch)

    # Create trainer
    trainer = DistillationTrainer(
        config=config,
        teacher=teacher,
        model=student,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=train_cfg['mixed_precision'],
        gradient_clip_norm=train_cfg['gradient_clip_norm'],
        accumulation_steps=accumulation_steps,
        checkpoint_dir=f"./checkpoints/distilled_{dataset}"
    )

    # Sanity check: a useful teacher should be far above chance on the validation set
    if config['distillation'].get('validate_teacher', True):
        trainer.validate(val_loader, model=trainer.teacher, desc="Teacher validation")

    # Training loop
    logger.info("Starting distillation training...")
    early_cfg = train_cfg.get('early_stopping', {})
    trainer.fit(
        train_loader,
        val_loader,
        num_epochs=train_cfg['num_epochs'],
        save_freq=train_cfg['save_freq'],
        early_stopping_patience=early_cfg.get('patience', 15),
        min_delta=early_cfg.get('min_delta', 0.0)
    )
    logger.info("Distillation training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with Knowledge Distillation")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'kinetics400'], help="Dataset name")
    parser.add_argument('--teacher-checkpoint', type=str, default=None,
                        help="Fine-tuned teacher checkpoint (overrides model.teacher.checkpoint)")

    args = parser.parse_args()
    train_distillation(args.config, args.dataset, args.teacher_checkpoint)
