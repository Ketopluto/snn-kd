"""
MViT Teacher Model Wrapper for Knowledge Distillation.
"""

import torch
import torch.nn as nn
from torchvision.models.video import mvit_v1_b, MViT_V1_B_Weights
from typing import Optional, Tuple
import logging

logger = logging.getLogger("KD_SNN")


class MViTTeacher(nn.Module):
    """
    MViT Teacher model wrapper with feature extraction capabilities.

    This wrapper loads a pretrained MViT model and provides methods for:
    - Forward pass with custom classification head
    - Loading a checkpoint fine-tuned on the target dataset
    - Intermediate feature extraction as a (B, C, T, H, W) volume

    A head created for a new label space (num_classes != 400) is randomly
    initialised: the teacher must be fine-tuned (training/train_teacher.py)
    before its logits are useful for distillation. `head_is_trained` tracks this.
    """

    def __init__(
        self,
        num_classes: int = 101,
        pretrained: bool = True,
        freeze: bool = True,
        feature_layer_idx: int = -2,
        checkpoint: Optional[str] = None
    ):
        """
        Initialize MViT Teacher.

        Args:
            num_classes: Number of output classes (modify head if != 400)
            pretrained: Whether to load Kinetics-400 pretrained weights
            freeze: Whether to freeze teacher parameters
            feature_layer_idx: Index of the transformer block to extract features from
            checkpoint: Optional fine-tuned teacher checkpoint (from train_teacher.py)
        """
        super().__init__()

        self.num_classes = num_classes
        self.feature_layer_idx = feature_layer_idx
        self.intermediate_features: Optional[torch.Tensor] = None
        self.intermediate_thw: Optional[Tuple[int, int, int]] = None

        # Load pretrained MViT
        if pretrained:
            weights = MViT_V1_B_Weights.KINETICS400_V1
            self.mvit = mvit_v1_b(weights=weights)
        else:
            self.mvit = mvit_v1_b(weights=None)

        self.head_is_trained = pretrained and num_classes == 400

        # Modify classification head if needed
        if num_classes != 400:
            # MViT head structure: dropout -> proj; replace the final projection
            in_features = self.mvit.head[-1].in_features
            self.mvit.head[-1] = nn.Linear(in_features, num_classes)

        if checkpoint is not None:
            self.load_finetuned(checkpoint)

        # Freeze parameters if required
        if freeze:
            self.freeze()

        # Register hook for feature extraction
        self._register_hooks()

    def _register_hooks(self) -> None:
        """
        Register a forward hook on the feature block. MViT blocks return
        (tokens, thw): tokens are (B, 1 + T*H*W, C) including the CLS token.
        """
        def hook_fn(module, input, output):
            self.intermediate_features, self.intermediate_thw = output

        target_layer = self.mvit.blocks[self.feature_layer_idx]
        target_layer.register_forward_hook(hook_fn)

    def load_finetuned(self, checkpoint_path: str) -> None:
        """
        Load weights saved by training/train_teacher.py.

        Args:
            checkpoint_path: Path to checkpoint containing 'model_state_dict'
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        self.load_state_dict(state_dict)
        self.head_is_trained = True

        logger.info(
            f"Loaded fine-tuned teacher from {checkpoint_path} "
            f"(epoch {checkpoint.get('epoch', 'unknown')}, best acc {checkpoint.get('best_acc', 'unknown')})"
        )

    def freeze(self) -> None:
        """
        Freeze all teacher Parameters.
        """
        for param in self.mvit.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self, head_only: bool = False) -> None:
        """
        Unfreeze teacher parameters for fine-tuning.

        Args:
            head_only: Only train the classification head (linear probe)
        """
        for name, param in self.mvit.named_parameters():
            param.requires_grad = not head_only or name.startswith('head.')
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
        Get features from the hooked block of the last forward pass.

        Returns:
            Feature volume of shape (B, C, T, H, W) (CLS token removed),
            or None if no forward pass has run
        """
        if self.intermediate_features is None:
            return None

        tokens = self.intermediate_features
        t, h, w = self.intermediate_thw
        if tokens.shape[1] == t * h * w + 1:
            tokens = tokens[:, 1:]

        batch_size, _, channels = tokens.shape
        return tokens.transpose(1, 2).reshape(batch_size, channels, t, h, w)

    def get_num_parameters(self) -> int:
        """
        Get total number of parameters.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters())
