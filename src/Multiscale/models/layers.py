"""
Custom layers for Spiking Neural Networks.
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, functional
from typing import Optional, Tuple


class LIFConv3D(nn.Module):
    """
    3D Convolutional layer followed by LIF neuron.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
        padding: Tuple[int, int, int] = (1, 1, 1),
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        surrogate_function: str = "ATan",
        alpha: float = 2.0,
        detach_reset: bool = True
    ):
        """
        Initialize LIF Conv3D layer.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: 3D kernel size
            stride: Stride for convolution
            padding: Padding for convolution
            tau: LIF time constant
            v_threshold: Spike threshold voltage
            v_reset: Reset voltage after spike
            surrogate_function: Surrogate gradient function name
            alpha: Surrogate gradient parameter
            detach_reset: Whether to detach reset in gradient computation
        """
        super().__init__()
        
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        
        # Select surrogate function
        if surrogate_function == "ATan":
            surrogate_func = surrogate.ATan(alpha=alpha)
        elif surrogate_function == "Sigmoid":
            surrogate_func = surrogate.Sigmoid(alpha=alpha)
        else:
            surrogate_func = surrogate.ATan(alpha=alpha)
        
        self.lif = neuron.LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_func,
            detach_reset=detach_reset
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (T, B, C, D, H, W)
            
        Returns:
            Spike output of shape (T, B, C', D', H', W')
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.lif(x)
        return x


class SpikeResidualBlock(nn.Module):
    """
    Residual block for SNNs with skip connections.
    """
    
    def __init__(
        self,
        channels: int,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        surrogate_function: str = "ATan",
        alpha: float = 2.0
    ):
        """
        Initialize Spike Residual Block.
        
        Args:
            channels: Number of channels
            tau: LIF time constant
            v_threshold: Spike threshold
            v_reset: Reset voltage
            surrogate_function: Surrogate gradient function
            alpha: Surrogate parameter
        """
        super().__init__()
        
        if surrogate_function == "ATan":
            surrogate_func = surrogate.ATan(alpha=alpha)
        else:
            surrogate_func = surrogate.ATan(alpha=alpha)
        
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.lif1 = neuron.LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_func,
            detach_reset=True
        )
        
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)
        self.lif2 = neuron.LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_func,
            detach_reset=True
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: Input tensor
            
        Returns:
            Output with residual added
        """
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.lif1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add residual
        out = out + identity
        out = self.lif2(out)
        
        return out


def count_spikes(spike_tensor: torch.Tensor) -> torch.Tensor:
    """
    Count spikes in a tensor efficiently.
    
    Args:
        spike_tensor: Tensor containing binary spikes
        
    Returns:
        Spike count tensor
    """
    return spike_tensor.sum()


def compute_spike_rate(spike_tensor: torch.Tensor) -> float:
    """
    Compute spike rate as percentage of active neurons.
    
    Args:
        spike_tensor: Tensor containing binary spikes
        
    Returns:
        Spike rate as percentage (0-100)
    """
    total_neurons = spike_tensor.numel()
    active_neurons = spike_tensor.sum().item()
    return (active_neurons / total_neurons) * 100.0 if total_neurons > 0 else 0.0
