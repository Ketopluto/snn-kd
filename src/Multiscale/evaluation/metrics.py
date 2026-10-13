"""
Metrics computation for SNN evaluation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
import time
from fvcore.nn import FlopCountAnalysis
import logging

logger = logging.getLogger("KD_SNN")


def compute_accuracy(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: str = "cuda",
    topk: Tuple[int, ...] = (1, 5)
) -> Dict[str, float]:
    """
    Compute top-k accuracy.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        device: Device for computation
        topk: Tuple of k values
        
    Returns:
        Dictionary with top-k accuracies
    """
    model.eval()
    correct = {k: 0 for k in topk}
    total = 0
    
    with torch.no_grad():
        for videos, labels in data_loader:
            videos = videos.to(device)
            labels = labels.to(device)
            
            # Rearrange if needed
            if videos.dim() == 5 and videos.shape[1] != 3:
                videos = videos.permute(0, 2, 1, 3, 4)
            
            outputs = model(videos)
            
            maxk = max(topk)
            _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
            pred = pred.t()
            correct_pred = pred.eq(labels.view(1, -1).expand_as(pred))
            
            for k in topk:
                correct_k = correct_pred[:k].reshape(-1).float().sum(0)
                correct[k] += correct_k.item()
            
            total += labels.size(0)
    
    accuracy = {f'top{k}': (correct[k] / total) * 100.0 for k in topk}
    
    return accuracy


def compute_spike_rate(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: str = "cuda",
    num_batches: int = 10
) -> Dict[str, float]:
    """
    Compute spike rate statistics.
    
    Args:
        model: SNN model
        data_loader: Data loader
        device: Device
        num_batches: Number of batches to evaluate
        
    Returns:
        Dictionary with spike rate statistics
    """
    model.eval()
    total_spikes = []
    total_neurons = []

    # Models with record_spikes() only keep spikes while recording is enabled
    recordable = hasattr(model, 'record_spikes')
    if recordable:
        model.record_spikes(True)

    with torch.no_grad():
        for batch_idx, (videos, _) in enumerate(data_loader):
            if batch_idx >= num_batches:
                break

            videos = videos.to(device)
            if videos.dim() == 5 and videos.shape[1] != 3:
                videos = videos.permute(0, 2, 1, 3, 4)

            _ = model(videos)

            # Get spike maps
            if hasattr(model, 'get_spike_maps'):
                spike_maps = model.get_spike_maps()
                for layer_name, spikes in spike_maps.items():
                    total_spikes.append(spikes.sum().item())
                    total_neurons.append(spikes.numel())

    if recordable:
        model.record_spikes(False)
    
    avg_spike_rate = (sum(total_spikes) / sum(total_neurons)) * 100.0 if total_neurons else 0.0
    
    return {
        'avg_spike_rate': avg_spike_rate,
        'total_spikes': sum(total_spikes),
        'total_neurons': sum(total_neurons)
    }


def compute_energy_consumption(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: str = "cuda",
    num_batches: int = 10,
    ac_energy: float = 0.9,  # pJ per AC operation
    mem_energy: float = 5.0  # pJ per memory access
) -> Dict[str, float]:
    """
    Compute energy consumption estimate.
    
    Args:
        model: SNN model
        data_loader: Data loader
        device: Device
        num_batches: Number of batches
        ac_energy: Energy per AC operation (pJ)
        mem_energy: Energy per memory access (pJ)
        
    Returns:
        Dictionary with energy statistics
    """
    spike_info = compute_spike_rate(model, data_loader, device, num_batches)
    
    # Estimate AC energy (spikes)
    total_spikes = spike_info['total_spikes']
    ac_energy_total = (total_spikes * ac_energy) / 1e9  # Convert pJ to mJ
    
    # Estimate memory energy (parameter accesses)
    num_params = sum(p.numel() for p in model.parameters())
    mem_accesses = num_params * num_batches
    mem_energy_total = (mem_accesses * mem_energy) / 1e9  # Convert pJ to mJ
    
    total_energy = ac_energy_total + mem_energy_total
    
    return {
        'ac_energy_mj': ac_energy_total,
        'mem_energy_mj': mem_energy_total,
        'total_energy_mj': total_energy,
        'avg_energy_per_sample_mj': total_energy / (num_batches * data_loader.batch_size)
    }


def compute_inference_latency(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: str = "cuda",
    num_batches: int = 100,
    warmup_batches: int = 10
) -> Dict[str, float]:
    """
    Compute inference latency statistics.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        device: Device
        num_batches: Number of batches to measure
        warmup_batches: Number of warmup batches
        
    Returns:
        Dictionary with latency statistics (in milliseconds)
    """
    model.eval()
    latencies = []
    
    with torch.no_grad():
        for batch_idx, (videos, _) in enumerate(data_loader):
            if batch_idx >= num_batches + warmup_batches:
                break
            
            videos = videos.to(device)
            if videos.dim() == 5 and videos.shape[1] != 3:
                videos = videos.permute(0, 2, 1, 3, 4)
            
            # Synchronize before timing
            if device == "cuda":
                torch.cuda.synchronize()
            
            start_time = time.time()
            _ = model(videos)
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            end_time = time.time()
            
            # Skip warmup batches
            if batch_idx >= warmup_batches:
                latency_ms = (end_time - start_time) * 1000.0
                latencies.append(latency_ms)
    
    return {
        'mean_latency_ms': np.mean(latencies),
        'std_latency_ms': np.std(latencies),
        'min_latency_ms': np.min(latencies),
        'max_latency_ms': np.max(latencies),
        'median_latency_ms': np.median(latencies)
    }


def compute_model_size(model: nn.Module) -> Dict[str, float]:
    """
    Compute model size statistics.
    
    Args:
        model: Model
        
    Returns:
        Dictionary with model size info
    """
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate size in MB (assuming float32)
    size_mb = (num_params * 4) / (1024 ** 2)
    
    return {
        'num_parameters': num_params,
        'num_trainable_parameters': num_trainable,
        'size_mb': size_mb
    }


def compute_flops(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 16, 224, 224),
    device: str = "cuda"
) -> Dict[str, int]:
    """
    Compute FLOPs and MACs.
    
    Args:
        model: Model
        input_shape: Input tensor shape (B, C, T, H, W)
        device: Device
        
    Returns:
        Dictionary with FLOP statistics
    """
    try:
        dummy_input = torch.randn(input_shape).to(device)
        flops = FlopCountAnalysis(model, dummy_input)
        
        return {
            'total_flops': flops.total(),
            'total_gmacs': flops.total() / 1e9
        }
    except Exception as e:
        logger.warning(f"Could not compute FLOPs: {str(e)}")
        return {'total_flops': 0, 'total_gmacs': 0.0}


def generate_confusion_matrix(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    num_classes: int,
    device: str = "cuda"
) -> np.ndarray:
    """
    Generate confusion matrix.
    
    Args:
        model: Model
        data_loader: Data loader
        num_classes: Number of classes
        device: Device
        
    Returns:
        Confusion matrix array
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for videos, labels in data_loader:
            videos = videos.to(device)
            if videos.dim() == 5 and videos.shape[1] != 3:
                videos = videos.permute(0, 2, 1, 3, 4)
            
            outputs = model(videos)
            _, preds = outputs.max(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    cm = sk_confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    
    return cm
