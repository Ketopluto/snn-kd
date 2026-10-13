"""
Spiking MS-ResNet3D: multi-step spiking 3D ResNet for video classification.

Design (each point fixes a problem in the previous SEW-style implementation):

- Membrane-shortcut (MS) residual blocks (Hu et al., "Advancing Spiking Neural
  Networks toward Deep Residual Learning"):

      x_{l+1} = shortcut(x_l) + BN(Conv(SN(BN(Conv(SN(x_l))))))

  The identity path carries real-valued membrane input, so a block can represent
  the identity exactly. Placing the LIF after the add (the old design) blocks the
  identity path: with tau=2 a single input spike only charges the membrane to 0.5,
  so the block emits nothing. Every convolution still receives binary spikes, so
  the network stays spike-driven (accumulate-only synaptic ops).

- Multi-step execution: tensors are (T, B, C, F, H, W). Conv/BN run on the T*B
  flattened batch, so BatchNorm statistics are shared across timesteps (tdBN-style)
  instead of being updated T times per iteration with timestep-dependent
  distributions. LIF neurons run in multi-step mode and can use the fused CuPy kernel.

- Clip encoding (default): the video is split into T consecutive chunks and
  timestep t sees chunk t, so the SNN's temporal dynamics integrate information
  across the video. The legacy "direct" encoding feeds the whole clip at every
  timestep, which costs T times more compute for repeated input.

- Temporal kernels are sized from the per-timestep temporal length: once a stage's
  temporal extent is 1, its convs use (1, 3, 3) kernels instead of 3x3x3 kernels
  whose outer temporal taps would only ever see zero padding.

- Standard 4-stage ResNet layout ending at 7x7 (224 input), with the last BN of each
  residual branch zero-initialised so every block starts as the identity.
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, functional, layer
from typing import Dict, List, Optional, Sequence, Tuple
import logging

logger = logging.getLogger("KD_SNN")

STAGE_NAMES = ('stage1', 'stage2', 'stage3', 'stage4')


def resolve_backend(backend: str) -> str:
    """Fall back to the PyTorch neuron backend when CuPy or CUDA is unavailable."""
    if backend != 'cupy':
        return backend
    if not torch.cuda.is_available():
        return 'torch'
    try:
        import cupy  # noqa: F401
    except ImportError:
        logger.warning("CuPy not installed; using the 'torch' neuron backend (slower). "
                       "Install cupy-cuda12x for the fused LIF kernel.")
        return 'torch'
    return 'cupy'


def make_neuron(
    neuron_type: str = "LIF",
    tau: float = 2.0,
    v_threshold: float = 1.0,
    surrogate_function: str = "ATan",
    alpha: float = 2.0,
    backend: str = "torch"
) -> nn.Module:
    """Create a multi-step spiking neuron (LIF or PLIF with learnable tau)."""
    if surrogate_function == "Sigmoid":
        surrogate_func = surrogate.Sigmoid(alpha=alpha)
    else:
        surrogate_func = surrogate.ATan(alpha=alpha)

    kwargs = dict(
        v_threshold=v_threshold,
        surrogate_function=surrogate_func,
        detach_reset=True,
        step_mode='m',
        backend=backend
    )
    if neuron_type == "PLIF":
        return neuron.ParametricLIFNode(init_tau=tau, **kwargs)
    return neuron.LIFNode(tau=tau, **kwargs)


def conv_bn(
    in_channels: int,
    out_channels: int,
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int] = (1, 1, 1)
) -> layer.SeqToANNContainer:
    """Conv3d + BatchNorm3d applied to (T, B, ...) by folding T into the batch."""
    padding = tuple(k // 2 for k in kernel_size)
    return layer.SeqToANNContainer(
        nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size,
                  stride=stride, padding=padding, bias=False),
        nn.BatchNorm3d(out_channels)
    )


class MSBlock3D(nn.Module):
    """
    Membrane-shortcut residual block for multi-step 3D SNNs.

    out = shortcut(x) + BN(Conv(SN(BN(Conv(SN(x))))))

    The downsample shortcut convolves the block's input spikes, so it is
    spike-driven as well.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int, int] = (1, 1, 1),
        temporal_kernel: Tuple[int, int] = (3, 3),
        neuron_cfg: Optional[dict] = None
    ):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            stride: (temporal, height, width) stride of the first conv
            temporal_kernel: Temporal kernel size of (conv1, conv2)
            neuron_cfg: Keyword arguments for make_neuron
        """
        super().__init__()
        neuron_cfg = neuron_cfg or {}

        self.sn1 = make_neuron(**neuron_cfg)
        self.conv_bn1 = conv_bn(in_channels, out_channels, (temporal_kernel[0], 3, 3), stride)
        self.sn2 = make_neuron(**neuron_cfg)
        self.conv_bn2 = conv_bn(out_channels, out_channels, (temporal_kernel[1], 3, 3))

        self.downsample = None
        if stride != (1, 1, 1) or in_channels != out_channels:
            self.downsample = conv_bn(in_channels, out_channels, (1, 1, 1), stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spikes = self.sn1(x)
        out = self.conv_bn2(self.sn2(self.conv_bn1(spikes)))
        identity = x if self.downsample is None else self.downsample(spikes)
        return out + identity


class SNNStudentLarge(nn.Module):
    """
    Spiking MS-ResNet3D for video classification.

    Stem (Conv-BN-MaxPool) -> 4 MS residual stages (C, 2C, 4C, 8C)
    -> LIF -> global average pool -> dropout -> FC, averaged over timesteps.
    """

    def __init__(
        self,
        num_classes: int = 101,
        timesteps: int = 4,
        in_channels: int = 3,
        base_channels: int = 48,
        layers: Sequence[int] = (2, 2, 2, 2),
        frames_per_clip: int = 16,
        encoding: str = "clip",
        neuron_type: str = "LIF",
        tau: float = 2.0,
        v_threshold: float = 1.0,
        surrogate_function: str = "ATan",
        alpha: float = 2.0,
        dropout: float = 0.3,
        backend: str = "torch",
        zero_init_residual: bool = True
    ):
        """
        Args:
            num_classes: Number of output classes
            timesteps: Number of SNN timesteps T
            in_channels: Input channels (3 for RGB)
            base_channels: Width of the first stage
            layers: Residual blocks per stage (4 stages)
            frames_per_clip: Frames in each input clip (sizes temporal kernels)
            encoding: 'clip' (split frames across timesteps) or 'direct' (repeat clip)
            neuron_type: 'LIF' or 'PLIF'
            tau: Membrane time constant (initial value for PLIF)
            v_threshold: Firing threshold
            surrogate_function: 'ATan' or 'Sigmoid'
            alpha: Surrogate gradient sharpness
            dropout: Dropout before the classifier
            backend: Neuron backend ('torch' or 'cupy')
            zero_init_residual: Zero-init the last BN of each residual branch
        """
        super().__init__()

        if len(layers) != len(STAGE_NAMES):
            raise ValueError(f"Expected {len(STAGE_NAMES)} stage depths, got {list(layers)}")
        if encoding not in ('clip', 'direct'):
            raise ValueError(f"Unknown encoding '{encoding}' (use 'clip' or 'direct')")
        if encoding == 'clip' and frames_per_clip % timesteps != 0:
            raise ValueError(
                f"Clip encoding needs frames_per_clip ({frames_per_clip}) divisible by "
                f"timesteps ({timesteps})"
            )

        self.num_classes = num_classes
        self.timesteps = timesteps
        self.in_channels = in_channels
        self.encoding = encoding

        neuron_cfg = dict(
            neuron_type=neuron_type,
            tau=tau,
            v_threshold=v_threshold,
            surrogate_function=surrogate_function,
            alpha=alpha,
            backend=resolve_backend(backend)
        )

        # Spike recording for evaluation (see record_spikes)
        self.spike_maps: Dict[str, torch.Tensor] = {}
        self._spike_hooks: List = []

        # ========== STEM ==========
        # Real-valued encoding layer; the first block's LIF turns it into spikes.
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=(3, 7, 7),
                      stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(base_channels),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ========== STAGES ==========
        widths = [base_channels * m for m in (1, 2, 4, 8)]
        spatial_strides = (1, 2, 2, 2)
        temporal_strides = (1, 1, 2, 2)
        t_len = frames_per_clip // timesteps if encoding == 'clip' else frames_per_clip

        in_ch = base_channels
        for name, width, depth, s_stride, t_stride in zip(
            STAGE_NAMES, widths, layers, spatial_strides, temporal_strides
        ):
            stage, t_len = self._make_stage(in_ch, width, depth, s_stride, t_stride, t_len, neuron_cfg)
            setattr(self, name, stage)
            in_ch = width

        # ========== HEAD ==========
        self.head_sn = make_neuron(**neuron_cfg)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_ch, num_classes)
        self.num_features = in_ch

        self._initialize_weights(zero_init_residual)

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        spatial_stride: int,
        temporal_stride: int,
        t_len: int,
        neuron_cfg: dict
    ) -> Tuple[nn.Sequential, int]:
        """Build a stage; returns it with its output temporal length per timestep."""
        # No temporal striding (or temporal taps) once a timestep holds a single frame
        t_stride = temporal_stride if t_len > 1 else 1
        out_t_len = (t_len - 1) // t_stride + 1

        blocks = []
        for i in range(num_blocks):
            in_len = t_len if i == 0 else out_t_len
            blocks.append(MSBlock3D(
                in_channels if i == 0 else out_channels,
                out_channels,
                stride=(t_stride, spatial_stride, spatial_stride) if i == 0 else (1, 1, 1),
                temporal_kernel=(3 if in_len > 1 else 1, 3 if out_t_len > 1 else 1),
                neuron_cfg=neuron_cfg
            ))
        return nn.Sequential(*blocks), out_t_len

    def _initialize_weights(self, zero_init_residual: bool) -> None:
        """Kaiming init for convs; optionally start every residual block as identity."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, MSBlock3D):
                    for bn in m.conv_bn2.modules():
                        if isinstance(bn, nn.BatchNorm3d):
                            nn.init.zeros_(bn.weight)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, C, F, H, W) video to the stem output sequence (T, B, C', F', H', W')."""
        if self.encoding == 'direct':
            # Identical input at every timestep: run the stem once and repeat it
            out = self.stem(x)
            return out.unsqueeze(0).expand(self.timesteps, *out.shape).contiguous()

        B, C, F, H, W = x.shape
        T = self.timesteps
        if F % T != 0:
            raise ValueError(f"Clip encoding needs frame count ({F}) divisible by timesteps ({T})")
        # (B, C, T*f, H, W) -> (T*B, C, f, H, W): timestep t sees frames [t*f, (t+1)*f)
        chunks = x.reshape(B, C, T, F // T, H, W).permute(2, 0, 1, 3, 4, 5).flatten(0, 1)
        out = self.stem(chunks)
        return out.view(T, B, *out.shape[1:])

    def _to_video_time(self, x: torch.Tensor) -> torch.Tensor:
        """(T, B, C, f, H, W) stage output -> (B, C, F', H, W) along video time."""
        if self.encoding == 'direct':
            return x.mean(dim=0)
        T, B, C, f, H, W = x.shape
        return x.permute(1, 2, 0, 3, 4, 5).reshape(B, C, T * f, H, W)

    def forward_features(
        self,
        x: torch.Tensor,
        feature_layers: Optional[Sequence[str]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass that also returns intermediate stage outputs for distillation.

        Args:
            x: Input video (B, C, F, H, W)
            feature_layers: Stage names to return (default: all stages)

        Returns:
            (logits (B, num_classes), {stage: features (B, C, F', H', W')}).
            Features keep their autograd graph so feature losses train the backbone.
        """
        functional.reset_net(self)
        feature_layers = STAGE_NAMES if feature_layers is None else feature_layers

        out = self._encode(x)
        features = {}
        for name in STAGE_NAMES:
            out = getattr(self, name)(out)
            if name in feature_layers:
                features[name] = self._to_video_time(out)

        spikes = self.head_sn(out)             # (T, B, C, f, h, w)
        pooled = spikes.mean(dim=(3, 4, 5))    # firing rate per channel: (T, B, C)
        logits = self.fc(self.dropout(pooled)).mean(dim=0)
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, T, H, W)

        Returns:
            Output logits of shape (B, num_classes)
        """
        logits, _ = self.forward_features(x, feature_layers=())
        return logits

    def record_spikes(self, enabled: bool = True) -> None:
        """
        Record the output spikes of every spiking neuron layer on each forward pass
        (exposed through get_spike_maps). Off by default to save memory in training.
        """
        for handle in self._spike_hooks:
            handle.remove()
        self._spike_hooks = []
        self.spike_maps.clear()

        if not enabled:
            return

        def make_hook(name: str):
            def hook(module, inputs, output):
                self.spike_maps[name] = output.detach().bool()
            return hook

        for name, module in self.named_modules():
            if isinstance(module, neuron.BaseNode):
                self._spike_hooks.append(module.register_forward_hook(make_hook(name)))

    def get_spike_maps(self) -> Dict[str, torch.Tensor]:
        """Get spikes recorded during the last forward pass (see record_spikes)."""
        return self.spike_maps

    def reset_states(self) -> None:
        """Reset all neuron states."""
        functional.reset_net(self)
        self.spike_maps.clear()

    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ========== Model Variants ==========
# Parameter counts are for the default 16-frame clip encoded over T=4 timesteps.

def snn_student_small(num_classes: int = 101, timesteps: int = 4, **kwargs) -> SNNStudentLarge:
    """Small variant: ~2.4M params, ResNet-10 depth, suitable for debugging."""
    kwargs.setdefault('base_channels', 32)
    kwargs.setdefault('layers', (1, 1, 1, 1))
    return SNNStudentLarge(num_classes=num_classes, timesteps=timesteps, **kwargs)


def snn_student_medium(num_classes: int = 101, timesteps: int = 4, **kwargs) -> SNNStudentLarge:
    """Medium variant: ~10.7M params, ResNet-18 depth, good balance of speed/accuracy."""
    kwargs.setdefault('base_channels', 48)
    kwargs.setdefault('layers', (2, 2, 2, 2))
    return SNNStudentLarge(num_classes=num_classes, timesteps=timesteps, **kwargs)


def snn_student_large(num_classes: int = 101, timesteps: int = 4, **kwargs) -> SNNStudentLarge:
    """Large variant: ~19M params, ResNet-18 depth at full width."""
    kwargs.setdefault('base_channels', 64)
    kwargs.setdefault('layers', (2, 2, 2, 2))
    return SNNStudentLarge(num_classes=num_classes, timesteps=timesteps, **kwargs)


STUDENT_VARIANTS = {
    'snn_student_small': snn_student_small,
    'snn_student_medium': snn_student_medium,
    'snn_student_large': snn_student_large,
}


def build_student(config: dict) -> nn.Module:
    """
    Build the student SNN described by a config dictionary.

    Uses SNNStudentLarge variants when `use_large_model` is true, otherwise the
    original small SNNStudent. `base_channels` / `layers` in the student config
    override the variant defaults.
    """
    model_cfg = config['model']['student']
    num_classes = config['dataset']['num_classes']

    if not config.get('use_large_model', False):
        from .snn_student import SNNStudent
        return SNNStudent(
            num_classes=num_classes,
            timesteps=model_cfg['timesteps'],
            tau=model_cfg.get('tau', 2.0),
            v_threshold=model_cfg.get('v_threshold', 1.0),
            v_reset=model_cfg.get('v_reset', 0.0),
            surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
            alpha=model_cfg.get('alpha', 2.0)
        )

    arch = model_cfg.get('architecture', 'snn_student_medium')
    if arch not in STUDENT_VARIANTS:
        raise ValueError(f"Unknown student architecture '{arch}'. Options: {list(STUDENT_VARIANTS)}")

    overrides = {k: model_cfg[k] for k in ('base_channels', 'layers') if k in model_cfg}
    return STUDENT_VARIANTS[arch](
        num_classes=num_classes,
        timesteps=model_cfg['timesteps'],
        frames_per_clip=config['dataset']['frames_per_clip'],
        encoding=model_cfg.get('encoding', 'clip'),
        neuron_type=model_cfg.get('neuron_type', 'LIF'),
        tau=model_cfg.get('tau', 2.0),
        v_threshold=model_cfg.get('v_threshold', 1.0),
        surrogate_function=model_cfg.get('surrogate_function', 'ATan'),
        alpha=model_cfg.get('alpha', 2.0),
        dropout=model_cfg.get('dropout', 0.3),
        backend=model_cfg.get('backend', 'torch'),
        zero_init_residual=model_cfg.get('zero_init_residual', True),
        **overrides
    )


if __name__ == "__main__":
    # Test the model
    print("Testing SNNStudentLarge...")

    model = snn_student_medium(num_classes=101, timesteps=4)
    print(f"Parameters: {model.get_num_parameters():,}")

    x = torch.randn(2, 3, 16, 224, 224)
    y, feats = model.forward_features(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    for name, f in feats.items():
        print(f"{name}: {tuple(f.shape)}")

    print("All tests passed!")
