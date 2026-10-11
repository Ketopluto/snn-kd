"""
SNN Comparator for comparing Distilled vs Vanilla SNNs.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional
import json
import logging
from pathlib import Path

from .metrics import (
    compute_accuracy,
    compute_spike_rate,
    compute_energy_consumption,
    compute_inference_latency,
    compute_model_size,
    compute_flops,
    generate_confusion_matrix
)

logger = logging.getLogger("KD_SNN")


class SNNComparator:
    """
    Comprehensive comparison framework for SNNs.
    
    Compares distilled SNN vs vanilla SNN across multiple metrics:
    - Accuracy (Top-1, Top-5)
    - Spike rate
    - Energy consumption
    - Inference latency
    - Model size
    - FLOPs
    """
    
    def __init__(
        self,
        distilled_model: nn.Module,
        vanilla_model: nn.Module,
        data_loader: DataLoader,
        num_classes: int,
        device: str = "cuda",
        output_dir: str = "./outputs"
    ):
        """
        Initialize comparator.
        
        Args:
            distilled_model: Distilled SNN model
            vanilla_model: Vanilla SNN model
            data_loader: Test data loader
            num_classes: Number of classes
            device: Device for computation
            output_dir: Directory to save results
        """
        # Keep models on CPU by default to save GPU memory
        # Move to GPU only when needed for evaluation
        self.distilled_model = distilled_model.cpu()
        self.vanilla_model = vanilla_model.cpu()
        self.data_loader = data_loader
        self.num_classes = num_classes
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results: Dict[str, Dict] = {
            'distilled': {},
            'vanilla': {},
            'comparison': {}
        }
    
    def _move_model_to_device(self, model: nn.Module) -> nn.Module:
        """Move model to evaluation device and clear cache."""
        if self.device == "cuda":
            torch.cuda.empty_cache()
        model = model.to(self.device)
        model.eval()
        return model
    
    def _move_model_to_cpu(self, model: nn.Module) -> nn.Module:
        """Move model back to CPU and clear GPU cache."""
        model = model.cpu()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return model
    
    def compare_accuracy(self) -> Dict[str, Dict]:
        """
        Compare accuracy between models.
        
        Returns:
            Dictionary with accuracy results
        """
        logger.info("Computing accuracy metrics...")
        
        # Move distilled model to GPU, evaluate, move back to CPU
        self.distilled_model = self._move_model_to_device(self.distilled_model)
        distilled_acc = compute_accuracy(
            self.distilled_model,
            self.data_loader,
            self.device
        )
        self.distilled_model = self._move_model_to_cpu(self.distilled_model)
        
        # Move vanilla model to GPU, evaluate, move back to CPU
        self.vanilla_model = self._move_model_to_device(self.vanilla_model)
        vanilla_acc = compute_accuracy(
            self.vanilla_model,
            self.data_loader,
            self.device
        )
        self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
        
        improvement = {
            f'{k}_improvement': distilled_acc[k] - vanilla_acc[k]
            for k in distilled_acc.keys()
        }
        
        results = {
            'distilled': distilled_acc,
            'vanilla': vanilla_acc,
            'improvement': improvement
        }
        
        logger.info(f"Distilled Top-1: {distilled_acc['top1']:.2f}%")
        logger.info(f"Vanilla Top-1: {vanilla_acc['top1']:.2f}%")
        logger.info(f"Improvement: {improvement['top1_improvement']:.2f}%")
        
        return results
    
    def compare_spike_rate(self, num_batches: int = 5) -> Dict[str, Dict]:
        """
        Compare spike rates.
        
        Args:
            num_batches: Number of batches to evaluate
            
        Returns:
            Dictionary with spike rate results
        """
        logger.info("Computing spike rates...")
        
        # Move distilled model to GPU, evaluate, move back to CPU
        self.distilled_model = self._move_model_to_device(self.distilled_model)
        distilled_spikes = compute_spike_rate(
            self.distilled_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.distilled_model = self._move_model_to_cpu(self.distilled_model)
        
        # Move vanilla model to GPU, evaluate, move back to CPU
        self.vanilla_model = self._move_model_to_device(self.vanilla_model)
        vanilla_spikes = compute_spike_rate(
            self.vanilla_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
        
        results = {
            'distilled': distilled_spikes,
            'vanilla': vanilla_spikes,
            'difference': {
                'spike_rate_diff': distilled_spikes['avg_spike_rate'] - vanilla_spikes['avg_spike_rate']
            }
        }
        
        logger.info(f"Distilled spike rate: {distilled_spikes['avg_spike_rate']:.2f}%")
        logger.info(f"Vanilla spike rate: {vanilla_spikes['avg_spike_rate']:.2f}%")
        
        return results
    
    def compare_energy_consumption(self, num_batches: int = 5) -> Dict[str, Dict]:
        """
        Compare energy consumption.
        
        Args:
            num_batches: Number of batches
            
        Returns:
            Dictionary with energy results
        """
        logger.info("Computing energy consumption...")
        
        # Move distilled model to GPU, evaluate, move back to CPU
        self.distilled_model = self._move_model_to_device(self.distilled_model)
        distilled_energy = compute_energy_consumption(
            self.distilled_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.distilled_model = self._move_model_to_cpu(self.distilled_model)
        
        # Move vanilla model to GPU, evaluate, move back to CPU
        self.vanilla_model = self._move_model_to_device(self.vanilla_model)
        vanilla_energy = compute_energy_consumption(
            self.vanilla_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
        
        energy_savings_pct = (
            (vanilla_energy['total_energy_mj'] - distilled_energy['total_energy_mj']) / 
            vanilla_energy['total_energy_mj'] * 100.0
        )
        
        results = {
            'distilled': distilled_energy,
            'vanilla': vanilla_energy,
            'savings': {
                'energy_savings_mj': vanilla_energy['total_energy_mj'] - distilled_energy['total_energy_mj'],
                'energy_savings_pct': energy_savings_pct
            }
        }
        
        logger.info(f"Distilled energy: {distilled_energy['total_energy_mj']:.4f} mJ")
        logger.info(f"Vanilla energy: {vanilla_energy['total_energy_mj']:.4f} mJ")
        logger.info(f"Energy savings: {energy_savings_pct:.2f}%")
        
        return results
    
    def compare_inference_latency(self, num_batches: int = 50) -> Dict[str, Dict]:
        """
        Compare inference latency.
        
        Args:
            num_batches: Number of batches
            
        Returns:
            Dictionary with latency results
        """
        logger.info("Computing inference latency...")
        
        # Move distilled model to GPU, evaluate, move back to CPU
        self.distilled_model = self._move_model_to_device(self.distilled_model)
        distilled_latency = compute_inference_latency(
            self.distilled_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.distilled_model = self._move_model_to_cpu(self.distilled_model)
        
        # Move vanilla model to GPU, evaluate, move back to CPU
        self.vanilla_model = self._move_model_to_device(self.vanilla_model)
        vanilla_latency = compute_inference_latency(
            self.vanilla_model,
            self.data_loader,
            self.device,
            num_batches
        )
        self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
        
        speedup = vanilla_latency['mean_latency_ms'] / distilled_latency['mean_latency_ms']
        
        results = {
            'distilled': distilled_latency,
            'vanilla': vanilla_latency,
            'speedup': {
                'latency_diff_ms': vanilla_latency['mean_latency_ms'] - distilled_latency['mean_latency_ms'],
                'speedup_factor': speedup
            }
        }
        
        logger.info(f"Distilled latency: {distilled_latency['mean_latency_ms']:.2f} ms")
        logger.info(f"Vanilla latency: {vanilla_latency['mean_latency_ms']:.2f} ms")
        logger.info(f"Speedup: {speedup:.2f}x")
        
        return results
    
    def compare_model_size(self) -> Dict[str, Dict]:
        """
        Compare model sizes.
        
        Returns:
            Dictionary with model size results
        """
        logger.info("Computing model sizes...")
        
        # Model size doesn't need GPU, compute on CPU
        distilled_size = compute_model_size(self.distilled_model)
        vanilla_size = compute_model_size(self.vanilla_model)
        
        results = {
            'distilled': distilled_size,
            'vanilla': vanilla_size,
            'difference': {
                'param_diff': vanilla_size['num_parameters'] - distilled_size['num_parameters'],
                'size_diff_mb': vanilla_size['size_mb'] - distilled_size['size_mb']
            }
        }
        
        logger.info(f"Distilled params: {distilled_size['num_parameters']:,}")
        logger.info(f"Vanilla params: {vanilla_size['num_parameters']:,}")
        
        return results
    
    def compare_flops(self) -> Dict[str, Dict]:
        """
        Compare FLOPs.
        
        Returns:
            Dictionary with FLOP results
        """
        logger.info("Computing FLOPs...")
        
        # Move distilled model to GPU, compute FLOPs, move back to CPU
        self.distilled_model = self._move_model_to_device(self.distilled_model)
        distilled_flops = compute_flops(self.distilled_model, device=self.device)
        self.distilled_model = self._move_model_to_cpu(self.distilled_model)
        
        # Move vanilla model to GPU, compute FLOPs, move back to CPU
        self.vanilla_model = self._move_model_to_device(self.vanilla_model)
        vanilla_flops = compute_flops(self.vanilla_model, device=self.device)
        self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
        
        results = {
            'distilled': distilled_flops,
            'vanilla': vanilla_flops
        }
        
        return results
    
    def compare_all(self) -> Dict[str, Dict]:
        """
        Run comprehensive comparison across all metrics.
        
        Returns:
            Complete comparison results
        """
        logger.info("=" * 60)
        logger.info("Starting comprehensive SNN comparison")
        logger.info("=" * 60)
        
        # Accuracy
        self.results['accuracy'] = self.compare_accuracy()
        
        # Spike rate
        self.results['spike_rate'] = self.compare_spike_rate()
        
        # Energy
        self.results['energy'] = self.compare_energy_consumption()
        
        # Latency
        self.results['latency'] = self.compare_inference_latency()
        
        # Model size
        self.results['model_size'] = self.compare_model_size()
        
        # FLOPs
        self.results['flops'] = self.compare_flops()
        
        logger.info("=" * 60)
        logger.info("Comparison completed!")
        logger.info("=" * 60)
        
        return self.results
    
    def compare_accuracy_multi_run(self, num_runs: int = 3) -> Dict[str, Dict]:
        """
        Evaluate accuracy over multiple runs for publication-quality mean±std reporting.
        Standard for peer-reviewed journals (Elsevier, Springer, IEEE).
        
        Args:
            num_runs: Number of evaluation runs
            
        Returns:
            Dictionary with mean, std, and individual run results
        """
        import numpy as np
        logger.info(f"Computing accuracy metrics over {num_runs} runs for statistical significance...")
        
        distilled_runs = []
        vanilla_runs = []
        
        for run in range(num_runs):
            logger.info(f"  Run {run + 1}/{num_runs}...")
            
            self.distilled_model = self._move_model_to_device(self.distilled_model)
            dist_acc = compute_accuracy(self.distilled_model, self.data_loader, self.device)
            self.distilled_model = self._move_model_to_cpu(self.distilled_model)
            distilled_runs.append(dist_acc['top1'])
            
            self.vanilla_model = self._move_model_to_device(self.vanilla_model)
            van_acc = compute_accuracy(self.vanilla_model, self.data_loader, self.device)
            self.vanilla_model = self._move_model_to_cpu(self.vanilla_model)
            vanilla_runs.append(van_acc['top1'])
        
        dist_arr = np.array(distilled_runs)
        van_arr = np.array(vanilla_runs)
        
        results = {
            'distilled': {'mean': float(dist_arr.mean()), 'std': float(dist_arr.std()), 'runs': distilled_runs},
            'vanilla': {'mean': float(van_arr.mean()), 'std': float(van_arr.std()), 'runs': vanilla_runs},
            'improvement': {'mean': float(dist_arr.mean() - van_arr.mean())}
        }
        
        logger.info(f"Distilled Top-1: {dist_arr.mean():.2f} ± {dist_arr.std():.2f}%")
        logger.info(f"Vanilla Top-1: {van_arr.mean():.2f} ± {van_arr.std():.2f}%")
        logger.info(f"Improvement: {dist_arr.mean() - van_arr.mean():.2f}%")
        
        return results
    
    def save_results(self, filename: str = "comparison_results.json") -> None:
        """
        Save comparison results to JSON.
        
        Args:
            filename: Output filename
        """
        output_path = self.output_dir / filename
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=4)
        
        logger.info(f"Results saved to {output_path}")
    
    def generate_markdown_table(self) -> str:
        """
        Generate markdown comparison table.
        
        Returns:
            Markdown formatted table string
        """
        if not self.results:
            self.compare_all()
        
        # Extract key metrics
        acc_dist = self.results['accuracy']['distilled']['top1']
        acc_van = self.results['accuracy']['vanilla']['top1']
        acc_imp = self.results['accuracy']['improvement']['top1_improvement']
        
        spike_dist = self.results['spike_rate']['distilled']['avg_spike_rate']
        spike_van = self.results['spike_rate']['vanilla']['avg_spike_rate']
        spike_diff = self.results['spike_rate']['difference']['spike_rate_diff']
        
        energy_dist = self.results['energy']['distilled']['total_energy_mj']
        energy_van = self.results['energy']['vanilla']['total_energy_mj']
        energy_sav = self.results['energy']['savings']['energy_savings_pct']
        
        lat_dist = self.results['latency']['distilled']['mean_latency_ms']
        lat_van = self.results['latency']['vanilla']['mean_latency_ms']
        lat_speedup = self.results['latency']['speedup']['speedup_factor']
        
        table = f"""
# SNN Comparison Results

| Metric | Distilled SNN | Vanilla SNN | Improvement |
|--------|---------------|-------------|-------------|
| Accuracy (Top-1) | {acc_dist:.2f}% | {acc_van:.2f}% | +{acc_imp:.2f}% |
| Spike Rate | {spike_dist:.2f}% | {spike_van:.2f}% | {spike_diff:+.2f}% |
| Energy (mJ) | {energy_dist:.4f} | {energy_van:.4f} | {energy_sav:.1f}% less |
| Latency (ms) | {lat_dist:.2f} | {lat_van:.2f} | {lat_speedup:.2f}x faster |

## Summary

- **Accuracy Gain**: {acc_imp:.2f} percentage points
- **Energy Efficiency**: {energy_sav:.1f}% reduction
- **Inference Speed**: {lat_speedup:.2f}x speedup
- **Spike Rate**: {spike_dist:.2f}% active neurons
"""
        
        return table
    
    def save_markdown_table(self, filename: str = "comparison_table.md") -> None:
        """
        Save markdown table to file.
        
        Args:
            filename: Output filename
        """
        table = self.generate_markdown_table()
        output_path = self.output_dir / filename
        
        with open(output_path, 'w') as f:
            f.write(table)
        
        logger.info(f"Markdown table saved to {output_path}")
