"""
Example script for running complete evaluation and comparison.
"""

import torch
import yaml
import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SNNStudent
from models.snn_student_large import snn_student_small, snn_student_medium, snn_student_large
from data import get_ucf101_csv_loaders, get_ucf101_csv_transforms
from evaluation import SNNComparator, SNNVisualizer
from utils import setup_logger


def create_model(config: dict):
    """Create SNN model based on config settings (same logic as training scripts)."""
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


def run_comparison(
    distilled_checkpoint: str,
    vanilla_checkpoint: str,
    config_path: str,
    dataset: str = "ucf101",
    output_dir: str = "./outputs"
):
    """
    Run comprehensive comparison between distilled and vanilla SNNs.
    
    Args:
        distilled_checkpoint: Path to distilled model checkpoint
        vanilla_checkpoint: Path to vanilla model checkpoint
        config_path: Path to configuration file
        dataset: Dataset name
        output_dir: Output directory for results
    """
    # Setup logging
    setup_logger()
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    print("Loading dataset...")
    if dataset == "ucf101":
        train_transform, val_transform = get_ucf101_csv_transforms(config)
        _, val_loader = get_ucf101_csv_loaders(
            root=config['dataset']['root'],
            batch_size=config['evaluation']['batch_size'],
            num_workers=4,
            frames_per_clip=config['dataset']['frames_per_clip'],
            train_transform=train_transform,
            val_transform=val_transform,
            pin_memory=False
        )
    else:
        raise ValueError(f"Dataset {dataset} not supported yet")
    
    # Load models (supports both small and large architectures based on config)
    print("Loading models...")
    
    use_large = config.get('use_large_model', False)
    arch = config['model']['student'].get('architecture', 'snn_student_medium') if use_large else 'SNNStudent'
    print(f"Using architecture: {arch} (use_large_model={use_large})")
    
    # Distilled model
    distilled_model = create_model(config)
    distilled_ckpt = torch.load(distilled_checkpoint, map_location=device)
    distilled_model.load_state_dict(distilled_ckpt['model_state_dict'])
    print(f"Distilled model loaded (Epoch: {distilled_ckpt['epoch']}, Best Acc: {distilled_ckpt.get('best_acc', 'N/A')}, Params: {distilled_model.get_num_parameters():,})")
    
    # Vanilla model
    vanilla_model = create_model(config)
    vanilla_ckpt = torch.load(vanilla_checkpoint, map_location=device)
    vanilla_model.load_state_dict(vanilla_ckpt['model_state_dict'])
    print(f"Vanilla model loaded (Epoch: {vanilla_ckpt['epoch']}, Best Acc: {vanilla_ckpt.get('best_acc', 'N/A')}, Params: {vanilla_model.get_num_parameters():,})")

    
    # Run comparison
    print("\n" + "="*60)
    print("Running Comprehensive Comparison")
    print("="*60 + "\n")
    
    comparator = SNNComparator(
        distilled_model=distilled_model,
        vanilla_model=vanilla_model,
        data_loader=val_loader,
        num_classes=config['dataset']['num_classes'],
        device=device,
        output_dir=output_dir
    )
    
    # Compare all metrics
    results = comparator.compare_all()
    
    # Save results
    comparator.save_results('comparison_results.json')
    comparator.save_markdown_table('comparison_table.md')
    
    # Generate visualizations
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60 + "\n")
    
    visualizer = SNNVisualizer(output_dir=output_dir)
    visualizer.plot_metrics_comparison(results)
    visualizer.plot_energy_breakdown(results)
    
    print("\n" + "="*60)
    print("Comparison Complete!")
    print("="*60)
    print(f"\nResults saved to: {output_dir}/")
    print(f"- comparison_results.json")
    print(f"- comparison_table.md")
    print(f"- metrics_comparison.png")
    print(f"- energy_breakdown.png")
    
    # Display summary
    print("\n" + comparator.generate_markdown_table())


def main():
    parser = argparse.ArgumentParser(description="Run SNN Comparison")
    parser.add_argument('--distilled', type=str, required=True,
                       help="Path to distilled model checkpoint")
    parser.add_argument('--vanilla', type=str, required=True,
                       help="Path to vanilla model checkpoint")
    parser.add_argument('--config', type=str, required=True,
                       help="Path to config file")
    parser.add_argument('--dataset', type=str, default='ucf101',
                       choices=['ucf101', 'kinetics400'],
                       help="Dataset name")
    parser.add_argument('--output', type=str, default='./outputs',
                       help="Output directory")
    
    args = parser.parse_args()
    
    run_comparison(
        distilled_checkpoint=args.distilled,
        vanilla_checkpoint=args.vanilla,
        config_path=args.config,
        dataset=args.dataset,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
