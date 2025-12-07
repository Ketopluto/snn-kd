"""
Test script to verify GPU training works before full training.
"""
import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import SNNStudent

print("="*60)
print("GPU Training Test")
print("="*60)

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Create a small SNN model
print("\nCreating SNN model...")
model = SNNStudent(
    num_classes=101,
    timesteps=4,
    tau=2.0,
    v_threshold=1.0,
    v_reset=0.0,
    surrogate_function="ATan",
    alpha=2.0
).to(device)

print(f"Model created with {model.get_num_parameters():,} parameters")
print(f"Model is on: {next(model.parameters()).device}")

# Test forward pass
print("\nTesting forward pass on GPU...")
batch_size = 2
dummy_input = torch.randn(batch_size, 3, 16, 224, 224).to(device)
print(f"Input shape: {dummy_input.shape}")
print(f"Input device: {dummy_input.device}")

try:
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Output device: {output.device}")
    print("\n✅ GPU test passed! Model runs on GPU successfully.")
    
    if device == 'cuda':
        print(f"\nGPU Memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"GPU Memory cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    
except Exception as e:
    print(f"\n❌ Error during forward pass: {e}")
    import traceback
    traceback.print_exc()

print("="*60)
