"""
Visualization suite for SNN comparison results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import json
import logging

logger = logging.getLogger("KD_SNN")

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100


class SNNVisualizer:
    """
    Visualization suite for SNN comparison and training results.
    """
    
    def __init__(self, output_dir: str = "./outputs"):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(
        self,
        distilled_history: Dict[str, List[float]],
        vanilla_history: Dict[str, List[float]],
        filename: str = "training_curves.png"
    ) -> None:
        """
        Plot training curves for distilled vs vanilla.
        
        Args:
            distilled_history: Distilled training history
            vanilla_history: Vanilla training history
            filename: Output filename
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        axes[0].plot(distilled_history['train_loss'], label='Distilled Train', linewidth=2)
        axes[0].plot(distilled_history['val_loss'], label='Distilled Val', linewidth=2, linestyle='--')
        axes[0].plot(vanilla_history['train_loss'], label='Vanilla Train', linewidth=2, alpha=0.7)
        axes[0].plot(vanilla_history['val_loss'], label='Vanilla Val', linewidth=2, linestyle='--', alpha=0.7)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[1].plot(distilled_history['train_acc'], label='Distilled Train', linewidth=2)
        axes[1].plot(distilled_history['val_acc'], label='Distilled Val', linewidth=2, linestyle='--')
        axes[1].plot(vanilla_history['train_acc'], label='Vanilla Train', linewidth=2, alpha=0.7)
        axes[1].plot(vanilla_history['val_acc'], label='Vanilla Val', linewidth=2, linestyle='--', alpha=0.7)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Training curves saved to {filename}")
    
    def plot_metrics_comparison(
        self,
        results: Dict[str, Dict],
        filename: str = "metrics_comparison.png"
    ) -> None:
        """
        Plot bar chart comparing metrics.
        
        Args:
            results: Comparison results dictionary
            filename: Output filename
        """
        metrics_data = {
            'Accuracy (%)': [
                results['accuracy']['distilled']['top1'],
                results['accuracy']['vanilla']['top1']
            ],
            'Spike Rate (%)': [
                results['spike_rate']['distilled']['avg_spike_rate'],
                results['spike_rate']['vanilla']['avg_spike_rate']
            ],
            'Energy (mJ)': [
                results['energy']['distilled']['total_energy_mj'],
                results['energy']['vanilla']['total_energy_mj']
            ],
            'Latency (ms)': [
                results['latency']['distilled']['mean_latency_ms'],
                results['latency']['vanilla']['mean_latency_ms']
            ]
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        models = ['Distilled SNN', 'Vanilla SNN']
        colors = ['#2ecc71', '#e74c3c']
        
        for idx, (metric_name, values) in enumerate(metrics_data.items()):
            ax = axes[idx]
            bars = ax.bar(models, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(f'{metric_name} Comparison', fontsize=13, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Metrics comparison saved to {filename}")
    
    def plot_energy_breakdown(
        self,
        results: Dict[str, Dict],
        filename: str = "energy_breakdown.png"
    ) -> None:
        """
        Plot energy breakdown (compute vs memory).
        
        Args:
            results: Comparison results
            filename: Output filename
        """
        models = ['Distilled SNN', 'Vanilla SNN']
        
        ac_energy = [
            results['energy']['distilled']['ac_energy_mj'],
            results['energy']['vanilla']['ac_energy_mj']
        ]
        
        mem_energy = [
            results['energy']['distilled']['mem_energy_mj'],
            results['energy']['vanilla']['mem_energy_mj']
        ]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars1 = ax.bar(x - width/2, ac_energy, width, label='Compute (AC)', color='#3498db', alpha=0.8)
        bars2 = ax.bar(x + width/2, mem_energy, width, label='Memory', color='#e67e22', alpha=0.8)
        
        ax.set_xlabel('Model', fontsize=13)
        ax.set_ylabel('Energy (mJ)', fontsize=13)
        ax.set_title('Energy Consumption Breakdown', fontsize=15, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}',
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Energy breakdown saved to {filename}")
    
    def plot_convergence_speed(
        self,
        distilled_history: Dict[str, List[float]],
        vanilla_history: Dict[str, List[float]],
        target_accuracy: float = 80.0,
        filename: str = "convergence_speed.png"
    ) -> None:
        """
        Plot convergence speed comparison.
        
        Args:
            distilled_history: Distilled training history
            vanilla_history: Vanilla training history
            target_accuracy: Target accuracy threshold
            filename: Output filename
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(distilled_history['val_acc']) + 1)
        
        ax.plot(epochs, distilled_history['val_acc'], 
               label='Distilled SNN', linewidth=2.5, color='#2ecc71')
        ax.plot(epochs, vanilla_history['val_acc'], 
               label='Vanilla SNN', linewidth=2.5, color='#e74c3c')
        ax.axhline(y=target_accuracy, color='gray', linestyle='--', 
                  linewidth=2, label=f'Target ({target_accuracy}%)')
        
        ax.set_xlabel('Epoch', fontsize=13)
        ax.set_ylabel('Validation Accuracy (%)', fontsize=13)
        ax.set_title('Convergence Speed Comparison', fontsize=15, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Convergence speed plot saved to {filename}")
    
    def plot_spike_heatmaps(
        self,
        spike_rates_per_layer: Dict[str, List[float]],
        filename: str = "spike_heatmaps.png"
    ) -> None:
        """
        Plot spike rate heatmaps per layer.
        
        Args:
            spike_rates_per_layer: Dictionary mapping layer names to spike rates
            filename: Output filename
        """
        layers = list(spike_rates_per_layer.keys())
        rates = [spike_rates_per_layer[layer] for layer in layers]
        
        # Convert to 2D array
        data = np.array(rates).reshape(len(layers), -1)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sns.heatmap(data, 
                   xticklabels=[f'T{i}' for i in range(data.shape[1])],
                   yticklabels=layers,
                   cmap='YlOrRd',
                   annot=True,
                   fmt='.2f',
                   cbar_kws={'label': 'Spike Rate (%)'},
                   ax=ax)
        
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Layer', fontsize=12)
        ax.set_title('Spike Rate Heatmap per Layer', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Spike heatmap saved to {filename}")
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: Optional[List[str]] = None,
        filename: str = "confusion_matrix.png",
        normalize: bool = True
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix array
            class_names: List of class names
            filename: Output filename
            normalize: Whether to normalize
        """
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # For large number of classes, don't show all labels
        if cm.shape[0] > 20:
            sns.heatmap(cm, cmap='Blues', ax=ax, cbar_kws={'label': 'Frequency'})
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            sns.heatmap(cm, 
                       xticklabels=class_names if class_names else range(cm.shape[0]),
                       yticklabels=class_names if class_names else range(cm.shape[0]),
                       cmap='Blues',
                       annot=False,
                       fmt='.2f' if normalize else 'd',
                       cbar_kws={'label': 'Normalized Frequency' if normalize else 'Count'},
                       ax=ax)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        title = 'Normalized Confusion Matrix' if normalize else 'Confusion Matrix'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {filename}")
    
    def generate_all_plots(
        self,
        results_path: str,
        distilled_history_path: Optional[str] = None,
        vanilla_history_path: Optional[str] = None
    ) -> None:
        """
        Generate all visualization plots from results.
        
        Args:
            results_path: Path to comparison results JSON
            distilled_history_path: Path to distilled training history
            vanilla_history_path: Path to vanilla training history
        """
        logger.info("Generating all visualization plots...")
        
        # Load results
        with open(results_path, 'r') as f:
            results = json.load(f)
        
        # Metrics comparison
        self.plot_metrics_comparison(results)
        
        # Energy breakdown
        self.plot_energy_breakdown(results)
        
        # Training curves (if history provided)
        if distilled_history_path and vanilla_history_path:
            with open(distilled_history_path, 'r') as f:
                distilled_history = json.load(f)
            with open(vanilla_history_path, 'r') as f:
                vanilla_history = json.load(f)
            
            self.plot_training_curves(distilled_history, vanilla_history)
            self.plot_convergence_speed(distilled_history, vanilla_history)
        
        logger.info("All plots generated successfully!")
