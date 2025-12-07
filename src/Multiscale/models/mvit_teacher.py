"""
MViT Teacher Model Wrapper for Knowledge Distillation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import mvit_v1_b, MViT_V1_B_Weights
from typing import Tuple, Optional, Dict


class MViTTeacher(nn.Module):
    """
    MViT Teacher model wrapper with feature extraction capabilities.
    
    This wrapper loads a pretrained MViT model and provides methods for:
    - Forward pass with custom classification head
    - Intermediate feature extraction
    - Class Activation Map (CAM) generation
    """
    
    def __init__(
        self,
        num_classes: int = 101,
        pretrained: bool = True,
        freeze: bool = True,
        feature_layer_idx: int = -2
    ):
        """
        Initialize MViT Teacher.
        
        Args:
            num_classes: Number of output classes (modify head if != 400)
            pretrained: Whether to load pretrained weights
            freeze: Whether to freeze teacher parameters
            feature_layer_idx: Index of layer to extract features from
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.feature_layer_idx = feature_layer_idx
        self.intermediate_features: Optional[torch.Tensor] = None
        
        # Load pretrained MViT
        if pretrained:
            weights = MViT_V1_B_Weights.KINETICS400_V1
            self.mvit = mvit_v1_b(weights=weights)
        else:
            self.mvit = mvit_v1_b(weights=None)
        
        # Modify classification head if needed
        if num_classes != 400:
            # MViT has a head with structure: norm -> squeeze -> proj
            # We need to replace the final projection layer
            in_features = self.mvit.head[-1].in_features
            self.mvit.head[-1] = nn.Linear(in_features, num_classes)
        
        # Freeze parameters if required
        if freeze:
            self.freeze()
        
        # Register hook for feature extraction
        self._register_hooks()
    
    def _register_hooks(self) -> None:
        """
        Register forward hooks to extract intermediate features.
        """
        def hook_fn(module, input, output):
            self.intermediate_features = output
        
        # MViT structure: conv_proj -> encoder (blocks) -> head
        # We'll extract from the encoder blocks
        if hasattr(self.mvit, 'blocks'):
            target_layer = self.mvit.blocks[self.feature_layer_idx]
            target_layer.register_forward_hook(hook_fn)
    
    def freeze(self) -> None:
        """
        Freeze all teacher Parameters.
        """
        for param in self.mvit.parameters():
            param.requires_grad = False
        self.eval()
    
    def unfreeze(self) -> None:
        """
        Unfreeze teacher parameters.
        """
        for param in self.mvit.parameters():
            param.requires_grad = True
        self.train()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through teacher.
        
        Args:
            x: Input tensor of shape (B, C, T, H, W)
            
        Returns:
            Output logits of shape (B, num_classes)
        """
        return self.mvit(x)
    
    def get_intermediate_features(self) -> Optional[torch.Tensor]:
        """
        Get intermediate features extracted during forward pass.
        
        Returns:
            Intermediate feature tensor or None if not extracted
        """
        return self.intermediate_features
    
    def generate_cam(
        self,
        features: torch.Tensor,
        class_idx: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Generate Class Activation Map (CAM) from features.
        
        Args:
            features: Feature tensor from intermediate layer
            class_idx: Target class index (if None, use predicted class)
            target_size: Target spatial size for upsampling (H, W)
            
        Returns:
            CAM tensor of shape (B, H, W) or (B, 1, H, W)
        """
        batch_size = features.shape[0]
        
        # For transformer features, we need to handle differently
        # MViT outputs are typically (B, num_patches, embed_dim)
        if len(features.shape) == 3:
            # Reshape to spatial dimensions
            # This is a simplified CAM - for production, use proper gradient-based CAM
            num_patches = features.shape[1]
            embed_dim = features.shape[2]
            
            # Assume square patches for simplicity
            spatial_size = int(num_patches ** 0.5)
            
            # Average across embedding dimension
            cam = features.mean(dim=2)  # (B, num_patches)
            
            # Reshape to spatial
            cam = cam.view(batch_size, spatial_size, spatial_size)
            
            # Normalize
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            
            # Upsample if target size specified
            if target_size is not None:
                cam = F.interpolate(
                    cam.unsqueeze(1),
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
                cam = cam.squeeze(1)
        else:
            # For convolutional features (B, C, H, W) or (B, C, D, H, W)
            # Take spatial mean
            if len(features.shape) == 5:  # (B, C, D, H, W)
                cam = features.mean(dim=[1, 2])  # (B, H, W)
            else:  # (B, C, H, W)
                cam = features.mean(dim=1)  # (B, H, W)
            
            # Normalize
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            
            if target_size is not None:
                cam = F.interpolate(
                    cam.unsqueeze(1),
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
                cam = cam.squeeze(1)
        
        return cam
    
    def get_num_parameters(self) -> int:
        """
        Get total number of parameters.
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters())
