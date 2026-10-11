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
            # Mean spikes across channels and depth (not sum, to match CAM scale)
            sam = spike_maps.mean(dim=[1, 2])  # (B, H, W)
        elif len(spike_maps.shape) == 4:  # (B, C, H, W)
            # Mean spikes across channels
            sam = spike_maps.mean(dim=1)  # (B, H, W)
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
    
    def normalize_map_softmax(self, activation_map: torch.Tensor) -> torch.Tensor:
        """
        Normalize activation map to probability distribution using softmax.
        
        Args:
            activation_map: Activation map tensor (B, H, W)
            
        Returns:
            Normalized map (B, H*W) as probabilities
        """
        batch_size = activation_map.shape[0]
        
        # Flatten spatial dimensions
        flat_map = activation_map.view(batch_size, -1)
        
        # Apply temperature scaling
        flat_map = flat_map / self.temperature
        
        # Softmax normalization for probabilities
        normalized = F.softmax(flat_map, dim=1)
        
        return normalized
    
    def normalize_map_log_softmax(self, activation_map: torch.Tensor) -> torch.Tensor:
        """
        Normalize activation map to log probability distribution using log_softmax.
        More numerically stable than log(softmax(x)).
        
        Args:
            activation_map: Activation map tensor (B, H, W)
            
        Returns:
            Normalized map (B, H*W) as log probabilities
        """
        batch_size = activation_map.shape[0]
        
        # Flatten spatial dimensions
        flat_map = activation_map.view(batch_size, -1)
        
        # Apply temperature scaling
        flat_map = flat_map / self.temperature
        
        # Log-softmax for numerical stability
        log_normalized = F.log_softmax(flat_map, dim=1)
        
        return log_normalized
    
    def forward(
        self,
        teacher_features: torch.Tensor,
        student_spikes: torch.Tensor,
        epoch: int = 1
    ) -> torch.Tensor:
        """
        Compute SAMD loss using KL divergence (standard for distillation).
        
        Uses 3-stage curriculum for loss capping:
        - Stage 1 (epochs 1-5): Hard cap at 20
        - Stage 2 (epochs 6+): Ramping cap = min(20 + 2*epoch, 60)
        
        Args:
            teacher_features: Teacher intermediate features (can be tuple)
            student_spikes: Student spike activation maps
            epoch: Current training epoch for curriculum-based capping
            
        Returns:
            SAMD loss value (clamped based on curriculum)
        """
        # Generate CAM and SAM - both will be resized to self.spatial_size
        cam = self.generate_cam(teacher_features)
        sam = self.generate_sam(student_spikes)
        
        # Early NaN/Inf check
        if torch.isnan(cam).any() or torch.isinf(cam).any():
            return torch.tensor(0.0, device=cam.device, requires_grad=True)
        if torch.isnan(sam).any() or torch.isinf(sam).any():
            return torch.tensor(0.0, device=sam.device, requires_grad=True)
        
        # Ensure both have the same spatial size
        target_h, target_w = self.spatial_size
        if cam.shape[-2:] != (target_h, target_w):
            cam = F.interpolate(cam.unsqueeze(1), size=self.spatial_size, mode='bilinear', align_corners=False).squeeze(1)
        if sam.shape[-2:] != (target_h, target_w):
            sam = F.interpolate(sam.unsqueeze(1), size=self.spatial_size, mode='bilinear', align_corners=False).squeeze(1)
        
        # Cast to float32 to prevent float16 underflow in softmax/KLDivLoss
        # In float16, softmax can produce exact 0.0, then KLDivLoss computes
        # target * log(target) = 0 * log(0) = 0 * (-inf) = NaN
        cam = cam.float()
        sam = sam.float()
        
        # Normalize distributions
        # Teacher: softmax for target probabilities
        # Student: log_softmax for numerical stability
        cam_dist = self.normalize_map_softmax(cam)  # (B, H*W) - probabilities
        sam_log_dist = self.normalize_map_log_softmax(sam)  # (B, H*W) - log probabilities
        
        # Clamp softmax output to prevent 0 * log(0) = NaN in KLDivLoss
        cam_dist = cam_dist.clamp(min=1e-8)
        
        # Verify shapes match
        if cam_dist.shape != sam_log_dist.shape:
            min_batch = min(cam_dist.shape[0], sam_log_dist.shape[0])
            cam_dist = cam_dist[:min_batch]
            sam_log_dist = sam_log_dist[:min_batch]
        
        # Compute KL divergence: KL(Student || Teacher)
        # KLDivLoss expects: input=log_probs, target=probs
        loss = self.kl_div(sam_log_dist, cam_dist)
        
        # Check for NaN/Inf in loss
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=loss.device, requires_grad=True)
        
        # Scale by temperature squared (standard KD practice)
        loss = loss * (self.temperature ** 2)
        
        # The ramping cap is causing instability as the loss value just follows the cap.
        # A small, fixed cap is safer and provides a more stable signal.
        samd_cap = 10.0
        
        loss = torch.clamp(loss, max=samd_cap)
        
        return loss

