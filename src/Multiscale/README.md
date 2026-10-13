# Knowledge Distillation: MViT → SNN for Video Action Recognition

A production-ready PyTorch implementation of knowledge distillation from MViT (Multiscale Vision Transformer) teacher models to energy-efficient SNN (Spiking Neural Network) student models for video action recognition on UCF-101 and Kinetics-400 datasets.

## 🎯 Key Features

- **Advanced Knowledge Distillation**: SAMD (Saliency-scaled Activation Map Distillation) + NLD (Noise-smoothed Logits Distillation)
- **Energy-Efficient SNNs**: Leaky Integrate-and-Fire (LIF) neurons with surrogate gradient training
- **Multi-Dataset Support**: UCF-101 (101 classes) and Kinetics-400 (400 classes)
- **Comprehensive Evaluation**: Accuracy, spike rate, energy consumption, inference latency, and model size metrics
- **Production-Ready**: Mixed precision training, gradient clipping, early stopping, checkpointing
- **Rich Visualizations**: Training curves, confusion matrices, energy breakdowns, spike rate heatmaps

## 📊 Performance Targets

| Metric | Target | Description |
|--------|--------|-------------|
| **Distilled SNN Accuracy** | >85% (UCF-101) | Top-1 accuracy on test set |
| **Energy Savings** | >70% vs ANN | Reduction in energy consumption |
| **Spike Rate** | <10% | Percentage of active neurons |
| **Inference Latency** | <50ms/video | GPU inference time |
| **Improvement over Vanilla** | +5% accuracy | Gain from knowledge distillation |

## 🏗️ Architecture

### Teacher Model
- **MViT-B**: Pretrained on Kinetics-400, then fine-tuned on the target dataset
  (`training/train_teacher.py`). Its new 101-class head is random until fine-tuned,
  so distillation refuses to run logit KD without a fine-tuned checkpoint.
- **Parameters**: ~36M
- **Role**: Provides soft targets and intermediate features

### Student Model (Spiking MS-ResNet3D, `use_large_model: true`)
- **Residual design**: membrane-shortcut blocks, `x + BN(Conv(LIF(BN(Conv(LIF(x))))))`.
  The shortcut carries real-valued membrane input, so blocks can pass the identity
  (a LIF placed after the add blocks it), while every conv still receives binary spikes.
- **Multi-step execution**: (T, B, C, F, H, W) tensors; BatchNorm statistics are shared
  across timesteps and LIF neurons can use the fused CuPy kernel.
- **Clip encoding**: the 16-frame clip is split into T=4 chunks, one per timestep, so the
  SNN's dynamics integrate the video over time (the old design repeated the full clip at
  every timestep: T× the compute for the same input).
- **Layout**: stem + 4 stages (C, 2C, 4C, 8C), zero-initialised residual branches,
  (1,3,3) kernels wherever a timestep holds a single frame.
- **Variants** (16 frames, T=4): small ~2.4M, medium ~10.7M, large ~19M parameters
- **Neurons**: LIF or PLIF (learnable τ), ATan surrogate gradient (α=2.0)

### Distillation Losses
```
Total Loss = 1.0×CE + 1.0×SAMD + 1.0×NLD

CE: Cross-entropy with ground truth (label smoothing, Mixup/CutMix targets)
SAMD: KL divergence between standardised teacher and student activation maps
      (channel mean of squared features) on a shared space-time grid,
      for student stages 3 and 4 vs. the teacher's (8, 7, 7) token grid
NLD: KL divergence between teacher and noise-smoothed student logits
Temperature τ = 4.0
```

## 📦 Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (for GPU training)
- 16GB GPU memory (recommended)

### Setup

```bash
# Clone repository
cd src/Multiscale

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; import spikingjelly; print('Setup complete!')"
```

## 📁 Dataset Preparation

### UCF-101

```bash
# Download UCF-101 dataset
mkdir -p data/UCF101
cd data/UCF101

# Download videos (replace with actual download command)
wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
unrar x UCF101.rar

# Download train/test splits
mkdir ../ucfTrainTestlist
cd ../ucfTrainTestlist
wget https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip
unzip UCF101TrainTestSplits-RecognitionTask.zip
```

**Update config**: Set `dataset.root` and `dataset.annotation_path` in `configs/ucf101_config.yaml`

### Kinetics-400

```bash
# Download Kinetics-400 (large dataset ~450GB)
# Follow official instructions: https://github.com/cvdfoundation/kinetics-dataset

mkdir -p data/Kinetics400
# ... download train and val splits
```

**Update config**: Set `dataset.root` in `configs/kinetics400_config.yaml`

## 🚀 Training

### 1. Vanilla SNN (Baseline)

Train SNN without knowledge distillation:

```bash
python training/train_vanilla.py \
    --config configs/ucf101_config.yaml \
    --dataset ucf101
```

**Expected Output:**
- Checkpoints saved to `checkpoints/vanilla_ucf101/`
- TensorBoard logs in `runs/`
- Best model at `checkpoints/vanilla_ucf101/best_model.pth`

### 2. Fine-tune the Teacher

The Kinetics-400 MViT needs a trained UCF-101 head before its logits mean anything:

```bash
python training/train_teacher.py \
    --config configs/ucf101_config.yaml \
    --dataset ucf101
```

**Expected Output:**
- Teacher checkpoint at `checkpoints/teacher_ucf101/best_model.pth`
  (the path configs read from `model.teacher.checkpoint`)
- Settings under `model.teacher.finetune`: `mode: full` fine-tunes everything,
  `mode: linear` trains only the head (fits small GPUs)

### 3. Knowledge Distillation

Train SNN with MViT teacher:

```bash
python training/train_distillation.py \
    --config configs/ucf101_config.yaml \
    --dataset ucf101
```

**Expected Output:**
- Teacher validation accuracy logged before training (sanity check)
- Checkpoints saved to `checkpoints/distilled_ucf101/`
- Improved accuracy over vanilla SNN

### Training Options

```bash
# For Kinetics-400
python training/train_distillation.py \
    --config configs/kinetics400_config.yaml \
    --dataset kinetics400

# Monitor training with TensorBoard
tensorboard --logdir runs/
# Open http://localhost:6006
```

### Training Tips

- **GPU Memory**: Reduce batch size if OOM errors occur
- **Early Stopping**: Training stops if no improvement for 15 epochs
- **Checkpoints**: Saved every 5 epochs + best model
- **Resume Training**: Load checkpoint with `--resume path/to/checkpoint.pth`

## 📈 Evaluation & Comparison

### Run Comprehensive Comparison

```python
import torch
from models import build_student
from data import build_dataloaders
from evaluation import SNNComparator
import yaml

# Load config
with open('configs/ucf101_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load data
_, val_loader = build_dataloaders(config, 'ucf101')

# Load models (architecture comes from the config)
distilled_model = build_student(config)
distilled_model.load_state_dict(torch.load('checkpoints/distilled_ucf101/best_model.pth')['model_state_dict'])

vanilla_model = build_student(config)
vanilla_model.load_state_dict(torch.load('checkpoints/vanilla_ucf101/best_model.pth')['model_state_dict'])

# Compare
comparator = SNNComparator(
    distilled_model=distilled_model,
    vanilla_model=vanilla_model,
    data_loader=val_loader,
    num_classes=101,
    device='cuda'
)

results = comparator.compare_all()
comparator.save_results('comparison_results.json')
comparator.save_markdown_table('comparison_table.md')
```

### Generate Visualizations

```python
from evaluation import SNNVisualizer

visualizer = SNNVisualizer(output_dir='./outputs')

# From saved results
visualizer.generate_all_plots(
    results_path='comparison_results.json',
    distilled_history_path='distilled_history.json',
    vanilla_history_path='vanilla_history.json'
)
```

**Output Files:**
- `training_curves.png`: Loss and accuracy over epochs
- `metrics_comparison.png`: Bar charts for all metrics
- `energy_breakdown.png`: Compute vs memory energy
- `convergence_speed.png`: Convergence comparison
- `confusion_matrix.png`: Classification confusion matrix

## 🎬 Inference

### Single Video Prediction

```bash
python inference.py \
    --video path/to/video.mp4 \
    --checkpoint checkpoints/distilled_ucf101/best_model.pth \
    --config configs/ucf101_config.yaml \
    --top-k 5
```

**Example Output:**
```
============================================================
Video: sample_video.mp4
Inference Time: 42.35 ms
============================================================

Top Predictions:
------------------------------------------------------------
1. BasketballDunk
   Confidence: 92.45%

2. Basketball
   Confidence: 5.23%

3. Volleyball
   Confidence: 1.12%
...
```

### Batch Prediction

```python
from inference import VideoClassifier

classifier = VideoClassifier(
    checkpoint_path='checkpoints/distilled_ucf101/best_model.pth',
    config_path='configs/ucf101_config.yaml'
)

video_paths = ['video1.mp4', 'video2.mp4', 'video3.mp4']
results = classifier.batch_predict(video_paths, top_k=3)

for result in results:
    print(f"{result['video_path']}: {result['predictions'][0]['class_name']}")
```

## 📊 Understanding Results

### Metrics Explained

1. **Top-1/Top-5 Accuracy**: Percentage of correct predictions in top-1/top-5
2. **Spike Rate**: % of neurons firing (lower = more efficient)
3. **Energy Consumption**: 
   - Compute (AC): 0.9 pJ per spike
   - Memory: 5 pJ per parameter access
   - Total in millijoules (mJ)
4. **Inference Latency**: Mean time per video (milliseconds)
5. **Model Size**: Parameters and memory footprint

### Example Results

```
| Metric | Distilled SNN | Vanilla SNN | Improvement |
|--------|---------------|-------------|-------------|
| Accuracy | 87.2% | 78.5% | +8.7% |
| Spike Rate | 8.3% | 12.1% | -3.8% |
| Energy | 12.4 mJ | 45.2 mJ | 72.6% less |
| Latency | 38.2 ms | 39.5 ms | 1.03x faster |
```

## 🔧 Configuration

### Key Parameters

```yaml
# configs/ucf101_config.yaml

model:
  student:
    architecture: snn_student_medium  # with use_large_model: true
    timesteps: 4  # SNN temporal steps
    encoding: clip  # frames split across timesteps ('direct' repeats the clip)
    neuron_type: LIF  # LIF or PLIF (learnable tau)
    tau: 2.0  # LIF time constant
    v_threshold: 1.0  # Spike threshold
  teacher:
    checkpoint: ./checkpoints/teacher_ucf101/best_model.pth  # from train_teacher.py

distillation:
  temperature: 4.0  # Softening parameter
  loss_weights:
    ce: 1.0  # Cross-entropy
    samd: 1.0  # Feature distillation
    nld: 1.0  # Logit distillation
  kd_layers: [stage3, stage4]

training:
  batch_size: 8
  num_epochs: 150
  optimizer:
    lr: 0.0005
    weight_decay: 0.05  # not applied to norm/bias/neuron parameters
  warmup:
    epochs: 5  # per-iteration warmup, then cosine decay
  label_smoothing: 0.1
  mixed_precision: true
  gradient_clip_norm: 1.0
```

See `configs/ucf101_config_4090_large.yaml` for the full set of options
(multi-scale crops, temporal jitter, Mixup/CutMix, random erasing).

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```yaml
# Reduce batch size in config
training:
  batch_size: 4  # or 2
  gradient_accumulation_steps: 2  # Maintain effective batch size
```

**2. Slow Data Loading**
```yaml
training:
  num_workers: 4  # Reduce if CPU bottleneck
  pin_memory: false  # Try if memory issues
```

**3. Dataset Not Found**
- Verify paths in config file
- Check `.gitignore` isn't blocking data/ folder
- Ensure videos are accessible

**4. Training Divergence**
- Reduce learning rate: `lr: 0.0001`
- Increase gradient clipping: `gradient_clip_norm: 0.5`
- Check data normalization

**5. Low Accuracy**
- Increase training epochs
- Adjust temperature: Try τ=1.0 to 4.0
- Tune loss weights

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@misc{mvit_snn_distillation,
  title={Knowledge Distillation from MViT to SNNs for Energy-Efficient Video Recognition},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/yourusername/mvit-snn-distillation}}
}
```

## 📄 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🙏 Acknowledgments

- **SpikingJelly**: SNN training framework
- **TorchVision**: Video models and datasets
- **PyTorch**: Deep learning framework

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check existing issues for solutions
- Review troubleshooting section above

## 🗺️ Roadmap

- [ ] Add support for more datasets (HMDB-51, Something-Something)
- [ ] Implement additional distillation methods
- [ ] Multi-GPU distributed training
- [ ] ONNX export for deployment
- [ ] Real-time video stream inference
- [ ] Web demo interface

---

**Happy Training! 🚀**
