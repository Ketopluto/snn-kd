"""
Clear GPU cache and monitor memory before training.
"""
import torch
import gc

print("="*60)
print("Clearing GPU Cache")
print("="*60)

if torch.cuda.is_available():
    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    
    # Show memory stats
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.4f} GB")
    print(f"Cached: {torch.cuda.memory_reserved(0) / 1024**3:.4f} GB")
    print(f"Free: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved(0)) / 1024**3:.2f} GB")
    print("\n✅ GPU cache cleared!")
else:
    print("⚠️  No CUDA device available")

print("="*60)
