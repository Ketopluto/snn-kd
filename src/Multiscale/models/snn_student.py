"""
Spiking Neural Network Student Model for Video Classification.
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, functional, layer
from typing import Dict, List, Tuple, Optional
from .layers import LIFConv3D, SpikeResidualBlock


class SNNStudent(nn.Module):
    """
    SNN Student model with 3D CNN backbone and LIF neurons.
    
    Architecture:
        - Conv3D (16 channels) -> LIF -> MaxPool3D
        - Conv3D (32 channels) -> LIF -> ResidualBlock -> MaxPool3D
        - Conv3D (64 channels) -> LIF -> ResidualBlock -> MaxPool3D
        - Adaptive Average Pooling
        - FC -> LIF
        - Output FC
    """
    
    def __init__(
        self,
        num_classes: int = 101,
        timesteps: int = 4,
        in_channels: int = 3,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        surrogate_function: str = "ATan",
        alpha: float = 2.0,
        backend: str = "torch"
    ):
        """
        Initialize SNN Student.
        
        Args:
            num_classes: Number of output classes
            timesteps: Number of time steps for SNN
            in_channels: Input channels (3 for RGB)
            tau: LIF time constant
            v_threshold: Spike threshold voltage
            v_reset: Reset voltage
            surrogate_function: Surrogate gradient function type
            alpha: Surrogate gradient parameter
            backend: Backend for SNN computation ('torch' or 'cupy')
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.timesteps = timesteps
        self.backend = backend
        
        # Select surrogate function
        if surrogate_function == "ATan":
            surrogate_func = surrogate.ATan(alpha=alpha)
        elif surrogate_function == "Sigmoid":
            surrogate_func = surrogate.Sigmoid(alpha=alpha)
        else:
            surrogate_func = surrogate.ATan(alpha=alpha)
        
        # Layer 1: Conv3D (16) + LIF
        self.conv1 = LIFConv3D(
            in_channels=in_channels,
            out_channels=16,
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            alpha=alpha
        )
        self.pool1 = layer.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        
        # Layer 2: Conv3D (32) + LIF + Residual
        self.conv2 = LIFConv3D(
            in_channels=16,
            out_channels=32,
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            alpha=alpha
        )
        self.res2 = SpikeResidualBlock(
            channels=32,
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            alpha=alpha
        )
        self.pool2 = layer.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        
        # Layer 3: Conv3D (64) + LIF + Residual
        self.conv3 = LIFConv3D(
            in_channels=32,
            out_channels=64,
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            alpha=alpha
        )
        self.res3 = SpikeResidualBlock(
            channels=64,
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            alpha=alpha
        )
        self.pool3 = layer.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        
        # Adaptive pooling
        self.adaptive_pool = layer.AdaptiveAvgPool3d((1, 1, 1))
        
        # FC layers
        self.fc1 = nn.Linear(64, 128, bias=False)
        self.lif_fc = neuron.LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_func,
            detach_reset=True
        )
        
        self.fc2 = nn.Linear(128, num_classes, bias=False)
        
        # Store spike maps for distillation
        self.spike_maps: Dict[str, torch.Tensor] = {}
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through SNN.
        
        Args:
            x: Input tensor of shape (B, C, T, H, W)
            
        Returns:
            Output logits of shape (B, num_classes)
        """
        # Reset neuron states
        functional.reset_net(self)
        
        # Rearrange input from (B, C, T, H, W) to (T, B, C, H, W) for temporal processing
        # But we need (T, B, C, D, H, W) for 3D conv
        # Actually, for video, input is (B, C, T, H, W) where T is frames
        # We need to convert to (T_steps, B, C, T_frames, H, W)
        
        batch_size = x.shape[0]
        
        # Repeat input for timesteps
        # Input: (B, C, T_frames, H, W)
        # We'll process each timestep
        outputs = []
        
        for t in range(self.timesteps):
            # Layer 1
            out = self.conv1(x)
            self.spike_maps['conv1'] = out.clone().detach()
            out = self.pool1(out)
            
            # Layer 2
            out = self.conv2(out)
            out = self.res2(out)
            self.spike_maps['conv2'] = out.clone().detach()
            out = self.pool2(out)
            
            # Layer 3
            out = self.conv3(out)
            out = self.res3(out)
            self.spike_maps['conv3'] = out.clone().detach()
            out = self.pool3(out)
            
            # Adaptive pooling: (B, C, T, H, W) -> (B, C, 1, 1, 1)
            out = self.adaptive_pool(out)
            
            # Flatten: (B, C, 1, 1, 1) -> (B, C)
            out = out.view(batch_size, -1)
            
            # FC layers
            out = self.fc1(out)
            out = self.lif_fc(out)
            self.spike_maps['fc'] = out.clone().detach()
            
            out = self.fc2(out)
            
            outputs.append(out)
        
        # Average outputs over timesteps
        output = torch.stack(outputs).mean(dim=0)
        
        return output
    
    def get_spike_maps(self) -> Dict[str, torch.Tensor]:
        """
        Get stored spike activation maps.
        
        Returns:
            Dictionary of spike maps from different layers
        """
        return self.spike_maps
    
    def reset_states(self) -> None:
        """
        Reset all neuron states.
        """
        functional.reset_net(self)
        self.spike_maps.clear()
    
    def get_num_parameters(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
