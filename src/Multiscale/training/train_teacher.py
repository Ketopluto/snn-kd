"""
Teacher Fine-tuning Script (MViT-B on the target dataset).

The Kinetics-400 MViT gets a new, randomly initialised classification head for
UCF-101. Its logits are meaningless until that head (and ideally the backbone) is
trained, so run this before distillation and set model.teacher.checkpoint to the
saved best_model.pth.

Settings come from model.teacher.finetune in the config; data, augmentation,
mixed precision and logging settings are shared with student training.
"""

import copy
import torch
import yaml
import argparse
import logging
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import MViTTeacher
from data import build_dataloaders
from utils import set_seed, setup_logger
from training.trainer import get_param_groups, build_optimizer_and_scheduler
from training.train_vanilla import VanillaSNNTrainer

logger = logging.getLogger("KD_SNN")

FINETUNE_DEFAULTS = {
    'mode': 'full',                 # 'full' fine-tuning or 'linear' (head only)
    'num_epochs': 10,
    'batch_size': 4,
    'gradient_accumulation_steps': 8,
    'lr': 5.0e-5,                   # backbone learning rate
    'head_lr_mult': 10.0,           # new head trains faster than the pretrained backbone
    'weight_decay': 0.05,
    'warmup_epochs': 1,
    'eta_min': 1.0e-6,
    'label_smoothing': 0.1,
    'mixup_alpha': 0.0,
    'cutmix_alpha': 0.0
}


def teacher_config(config: dict) -> dict:
    """Derive the teacher fine-tuning config from the main config."""
    finetune = {**FINETUNE_DEFAULTS, **config['model']['teacher'].get('finetune', {})}

    tconf = copy.deepcopy(config)
    tconf['model']['teacher']['finetune'] = finetune
    tconf['training'].update({
        'num_epochs': finetune['num_epochs'],
        'batch_size': finetune['batch_size'],
        'gradient_accumulation_steps': finetune['gradient_accumulation_steps'],
        'optimizer': {
            'type': 'AdamW',
            'lr': finetune['lr'],
            'weight_decay': finetune['weight_decay'],
            'betas': [0.9, 0.999]
        },
        'warmup': {'epochs': finetune['warmup_epochs'], 'start_lr': 0.0},
        'scheduler': {'eta_min': finetune['eta_min']},
        'label_smoothing': finetune['label_smoothing'],
        'save_freq': finetune['num_epochs'],
        'early_stopping': {'patience': finetune['num_epochs'], 'min_delta': 0.0}
    })
    tconf['preprocessing']['mixup_alpha'] = finetune['mixup_alpha']
    tconf['preprocessing']['cutmix_alpha'] = finetune['cutmix_alpha']
    return tconf


def train_teacher(config_path: str, dataset: str = "ucf101") -> str:
    """
    Fine-tune the MViT teacher.

    Args:
        config_path: Path to configuration file
        dataset: Dataset name ('ucf101' or 'kinetics400')

    Returns:
        Path to the best teacher checkpoint
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = teacher_config(yaml.safe_load(f))
    finetune = config['model']['teacher']['finetune']

    # Set random seed
    set_seed(config['seed'], deterministic=config.get('deterministic', False))

    # Setup logging
    log_file = Path(config['logging']['log_dir']) / "teacher_finetuning.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logger(log_file=str(log_file))

    logger.info(f"Fine-tuning MViT teacher on {dataset.upper()} ({finetune['mode']} mode)")
    logger.info(f"Configuration: {config_path}")

    # Device
    device = config['device'] if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Load dataset
    train_loader, val_loader = build_dataloaders(config, dataset)
    logger.info(f"Loaded {len(train_loader)} training batches, {len(val_loader)} validation batches")

    # Teacher with a fresh head for the target classes
    teacher = MViTTeacher(
        num_classes=config['dataset']['num_classes'],
        pretrained=True,
        freeze=False,
        feature_layer_idx=config['model']['teacher'].get('feature_layer', -2)
    )
    teacher.unfreeze(head_only=finetune['mode'] == 'linear')

    # Parameter groups: pretrained backbone at lr, new head at lr * head_lr_mult
    head = [(n, p) for n, p in teacher.named_parameters() if n.startswith('mvit.head.')]
    body = [(n, p) for n, p in teacher.named_parameters() if not n.startswith('mvit.head.')]
    param_groups = (
        get_param_groups(body, finetune['weight_decay'], lr=finetune['lr']) +
        get_param_groups(head, finetune['weight_decay'], lr=finetune['lr'] * finetune['head_lr_mult'])
    )
    trainable = sum(p.numel() for g in param_groups for p in g['params'])
    logger.info(f"Trainable teacher parameters: {trainable:,} / {teacher.get_num_parameters():,}")

    train_cfg = config['training']
    accumulation_steps = train_cfg['gradient_accumulation_steps']
    steps_per_epoch = -(-len(train_loader) // accumulation_steps)
    optimizer, scheduler = build_optimizer_and_scheduler(
        teacher, config, steps_per_epoch, param_groups=param_groups
    )

    checkpoint_dir = f"./checkpoints/teacher_{dataset}"
    trainer = VanillaSNNTrainer(
        config=config,
        log_comment="_teacher",
        model=teacher,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=train_cfg['mixed_precision'],
        gradient_clip_norm=train_cfg['gradient_clip_norm'],
        accumulation_steps=accumulation_steps,
        checkpoint_dir=checkpoint_dir
    )

    logger.info("Starting teacher fine-tuning...")
    trainer.fit(
        train_loader,
        val_loader,
        num_epochs=train_cfg['num_epochs'],
        save_freq=train_cfg['save_freq'],
        early_stopping_patience=train_cfg['early_stopping']['patience']
    )

    best_path = str(Path(checkpoint_dir) / "best_model.pth")
    logger.info(f"Teacher fine-tuning completed! Set model.teacher.checkpoint: {best_path}")
    return best_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune the MViT teacher")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                        choices=['ucf101', 'kinetics400'], help="Dataset name")

    args = parser.parse_args()
    train_teacher(args.config, args.dataset)
