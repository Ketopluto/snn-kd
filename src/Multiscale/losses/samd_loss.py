"""
SAMD (Saliency-scaled Activation Map Distillation) Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SAMDLoss(nn.Module):
    """
    Saliency-scaled Activation Map Distillation Loss.
    
    This loss aligns the spatial attention between teacher's Class Activation Maps (CAM)
    and student's Spike Activation Maps (SAM) using KL divergence.
    """
    
    def __init__(self, temperature: float = 2.0, spatial_size: Tuple[int, int] = (7, 7)):
        """
        Initialize SAMD Loss.
        
        Args:
            temperature: Temperature for softening distributions
            spatial_size: Target spatial size for alignment (H, W)
        """
        super().__init__()
        self.temperature = temperature
        self.spatial_size = spatial_size
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def generate_cam(self, features: torch.Tensor) -> torch.Tensor:
        """
        Generate Class Activation Map from features.
        
        Args:
            features: Feature tensor or tuple of tensors from teacher
            
        Returns:
            CAM of shape (B, H, W)
        """
        # Handle tuple of features (e.g., from MViT hook)
        if isinstance(features, tuple):
            features = features[0]  # Take first element
        
        # Handle different feature shapes
        if len(features.shape) == 5:  # (B, C, D, H, W)
            # Average over depth and channels for video features
            cam = features.mean(dim=[1, 2])  # -> (B, H, W)
        elif len(features.shape) == 4:  # (B, C, H, W)
            # Average over channels
            cam = features.mean(dim=1)  # -> (B, H, W)
        elif len(features.shape) == 3:  # (B, N, C) - transformer features
            # For transformers, we can't assume spatial layout
            # Instead, average across channels and use adaptive pooling
            B, N, C = features.shape
            
            # Average across channel dimension
            cam = features.mean(dim=2)  # (B, N)
            
            # Reshape to approximate square for pooling
            # We'll just use a reasonable grid size that fits
            import math
            approx_h = int(math.sqrt(N))
            approx_w = (N + approx_h - 1) // approx_h  # Ceiling division
            
            # Pad if necessary
            total_needed = approx_h * approx_w
            if total_needed > N:
                # Pad with zeros
                padding = total_needed - N
                cam = F.pad(cam, (0, padding), value=0)  # (B, total_needed)
            
            # Reshape to grid
            cam = cam.view(B, approx_h, approx_w)
        else:
            raise ValueError(f"Unsupported feature shape: {features.shape}")
        
        # Upsample to target size
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=self.spatial_size,
            mode='bilinear',
            align_corners=False
        ).squeeze(1)
        
        return cam
    
    def generate_sam(self, spike_maps: torch.Tensor) -> torch.Tensor:
        """
        Generate Spike Activation Map from student spike outputs.
        
        Args:
            spike_maps: Student spike tensor
            
        Returns:
            SAM of shape (B, H, W)
        """
        # Handle different spike map shapes
        if len(spike_maps.shape) == 5:  # (B, C, D, H, W)
            # Sum spikes across channels and depth
            sam = spike_maps.sum(dim=[1, 2])  # (B, H, W)
        elif len(spike_maps.shape) == 4:  # (B, C, H, W)
            # Sum spikes across channels
            sam = spike_maps.sum(dim=1)  # (B, H, W)
        elif len(spike_maps.shape) == 3:  # (B, H, W)
            sam = spike_maps
        else:
            # For other shapes, take appropriate mean
            sam = spike_maps.mean(dim=1) if spike_maps.dim() > 2 else spike_maps
        
        # Ensure 3D (B, H, W)
        if sam.dim() == 2:
            sam = sam.unsqueeze(0)
        
        # Upsample to target size
        sam = F.interpolate(
            sam.unsqueeze(1),
            size=self.spatial_size,
            mode='bilinear',
            align_corners=False
        ).squeeze(1)
        
        return sam
    
    def normalize_map(self, activation_map: torch.Tensor) -> torch.Tensor:
        """
        Normalize activation map to probability distribution.
        
        Args:
            activation_map: Activation map tensor (B, H, W)
            
        Returns:
            Normalized map (B, H*W)
        """
        batch_size = activation_map.shape[0]
        
        # Flatten spatial dimensions
        flat_map = activation_map.view(batch_size, -1)
        
        # Apply temperature
        flat_map = flat_map / self.temperature
        
        # Softmax normalization
        normalized = F.softmax(flat_map, dim=1)
        
        return normalized
    
    def forward(
        self,
        teacher_features: torch.Tensor,
        student_spikes: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute SAMD loss.
        
        Args:
            teacher_features: Teacher intermediate features (can be tuple)
            student_spikes: Student spike activation maps
            
        Returns:
            SAMD loss value
        """
        # Generate CAM and SAM
        cam = self.generate_cam(teacher_features)
        sam = self.generate_sam(student_spikes)
        
        # Normalize to distributions
        cam_dist = self.normalize_map(cam)
        sam_dist = self.normalize_map(sam)
        
        # Compute KL divergence
        # KL(Teacher || Student) - teacher is target
        loss = self.kl_div(
            F.log_softmax(sam_dist / self.temperature, dim=1),
            F.softmax(cam_dist / self.temperature, dim=1)
        )
        
        # Scale by temperature squared (standard KD practice)
        loss = loss * (self.temperature ** 2)
        
        return loss
