"""
Test and demonstrate auto-configuration system.
Detects your hardware and shows optimal settings.
"""

import yaml
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import AutoConfig, auto_configure_training

def main():
    print("="*60)
    print("GPU Auto-Configuration Test")
    print("="*60)
    
    # Load original config
    with open('configs/ucf101_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("\nOriginal Configuration:")
    print(f"  Batch Size: {config['training']['batch_size']}")
    print(f"  Num Workers: {config['training']['num_workers']}")
    print(f"  Frames per Clip: {config['dataset']['frames_per_clip']}")
    print(f"  Crop Size: {config['preprocessing']['crop_size']}")
    
    # Auto-configure
    optimized_config = auto_configure_training(config)
    
    print("\nOptimized Configuration:")
    print(f"  Batch Size: {optimized_config['training']['batch_size']}")
    print(f"  Gradient Accumulation: {optimized_config['training']['gradient_accumulation_steps']}")
    print(f"  Effective Batch Size: {optimized_config['training']['batch_size'] * optimized_config['training']['gradient_accumulation_steps']}")
    print(f"  Num Workers: {optimized_config['training']['num_workers']}")
    print(f"  Frames per Clip: {optimized_config['dataset']['frames_per_clip']}")
    print(f"  Crop Size: {optimized_config['preprocessing']['crop_size']}")
    print(f"  Device: {optimized_config['device']}")
    
    # Memory estimation
    auto_cfg = AutoConfig()
    gpu_mem, ram_mem = auto_cfg.estimate_memory_usage(optimized_config)
    
    print("\nEstimated Memory Usage:")
    print(f"  GPU: {gpu_mem:.2f} GB (Available: {auto_cfg.gpu_memory_gb:.2f} GB)")
    print(f"  RAM: {ram_mem:.2f} GB (Available: {auto_cfg.ram_gb:.2f} GB)")
    
    print("\n" + "="*60)
    print("✅ Auto-configuration successful!")
    print("="*60)
    
    # Save optimized config
    output_path = 'configs/ucf101_config_optimized.yaml'
    with open(output_path, 'w') as f:
        yaml.dump(optimized_config, f, default_flow_style=False)
    
    print(f"\nOptimized config saved to: {output_path}")
    print("You can now use this config for training!")

if __name__ == "__main__":
    main()
