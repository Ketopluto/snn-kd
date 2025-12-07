"""
Auto-configuration based on available GPU memory.
Automatically scales batch size, workers, and other settings.
"""

import torch
import psutil
import logging
from typing import Dict, Tuple

logger = logging.getLogger("KD_SNN")


class AutoConfig:
    """
    Automatically configure training parameters based on hardware.
    """
    
    def __init__(self):
        self.gpu_available = torch.cuda.is_available()
        self.gpu_memory_gb = 0
        self.cpu_cores = psutil.cpu_count(logical=False)
        self.ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        
        if self.gpu_available:
            self.gpu_name = torch.cuda.get_device_name(0)
            self.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    
    def get_optimal_batch_size(self, base_memory_per_sample_gb: float = 0.5) -> int:
        """
        Calculate optimal batch size based on GPU memory.
        
        Args:
            base_memory_per_sample_gb: Estimated memory per sample (GB)
            
        Returns:
            Optimal batch size
        """
        if not self.gpu_available:
            return 1  # CPU mode
        
        # Reserve 1GB for model and overhead
        available_memory = self.gpu_memory_gb - 1.0
        
        # Calculate max batch size
        max_batch_size = int(available_memory / base_memory_per_sample_gb)
        
        # Clamp to reasonable range
        batch_size = max(1, min(max_batch_size, 32))
        
        # Round down to power of 2 for efficiency
        import math
        batch_size = 2 ** int(math.log2(batch_size))
        
        return batch_size
    
    def get_gradient_accumulation_steps(self, batch_size: int, target_batch_size: int = 8) -> int:
        """
        Calculate gradient accumulation steps to reach target effective batch size.
        
        Args:
            batch_size: Actual batch size that fits in memory
            target_batch_size: Desired effective batch size
            
        Returns:
            Number of accumulation steps
        """
        if batch_size >= target_batch_size:
            return 1
        
        return max(1, target_batch_size // batch_size)
    
    def get_num_workers(self) -> int:
        """
        Get optimal number of data loading workers.
        
        Returns:
            Number of workers
        """
        # Use CPU cores but cap at reasonable value
        return min(self.cpu_cores, 8)
    
    def get_video_settings(self) -> Dict[str, int]:
        """
        Get optimal video processing settings based on GPU memory.
        
        Returns:
            Dictionary with frames_per_clip and crop_size
        """
        if self.gpu_memory_gb >= 20:  # High-end GPU (4090, A100, etc.)
            return {
                'frames_per_clip': 16,
                'crop_size': 224,
                'resize': 256
            }
        elif self.gpu_memory_gb >= 10:  # Mid-range GPU (3080, 3090, etc.)
            return {
                'frames_per_clip': 16,
                'crop_size': 224,
                'resize': 256
            }
        elif self.gpu_memory_gb >= 6:  # Entry mid-range (3060, 3070, etc.)
            return {
                'frames_per_clip': 12,
                'crop_size': 192,
                'resize': 224
            }
        else:  # Low VRAM (3050, mobile GPUs)
            return {
                'frames_per_clip': 8,
                'crop_size': 160,
                'resize': 192
            }
    
    def auto_configure(self, config: Dict) -> Dict:
        """
        Automatically configure training settings.
        
        Args:
            config: Original config dictionary
            
        Returns:
            Updated config with optimal settings
        """
        logger.info("="*60)
        logger.info("Auto-Configuration")
        logger.info("="*60)
        
        if self.gpu_available:
            logger.info(f"GPU: {self.gpu_name}")
            logger.info(f"GPU Memory: {self.gpu_memory_gb:.2f} GB")
        else:
            logger.info("GPU: Not available (CPU mode)")
        
        logger.info(f"CPU Cores: {self.cpu_cores}")
        logger.info(f"RAM: {self.ram_gb:.2f} GB")
        
        # Get optimal settings
        batch_size = self.get_optimal_batch_size()
        video_settings = self.get_video_settings()
        num_workers = self.get_num_workers()
        grad_accum = self.get_gradient_accumulation_steps(batch_size, target_batch_size=8)
        
        # Update config
        config['training']['batch_size'] = batch_size
        config['training']['num_workers'] = num_workers
        config['training']['gradient_accumulation_steps'] = grad_accum
        config['dataset']['frames_per_clip'] = video_settings['frames_per_clip']
        config['preprocessing']['crop_size'] = video_settings['crop_size']
        config['preprocessing']['resize'] = video_settings['resize']
        
        # Adjust device
        config['device'] = 'cuda' if self.gpu_available else 'cpu'
        
        logger.info("")
        logger.info("Optimized Settings:")
        logger.info(f"  Batch Size: {batch_size}")
        logger.info(f"  Gradient Accumulation: {grad_accum} (effective batch: {batch_size * grad_accum})")
        logger.info(f"  Num Workers: {num_workers}")
        logger.info(f"  Frames per Clip: {video_settings['frames_per_clip']}")
        logger.info(f"  Crop Size: {video_settings['crop_size']}")
        logger.info(f"  Device: {config['device']}")
        logger.info("="*60)
        
        return config
    
    def estimate_memory_usage(self, config: Dict) -> Tuple[float, float]:
        """
        Estimate memory usage for given config.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            Tuple of (estimated_gpu_memory_gb, estimated_ram_gb)
        """
        batch_size = config['training']['batch_size']
        frames = config['dataset']['frames_per_clip']
        crop_size = config['preprocessing']['crop_size']
        
        # Rough estimation
        # Video: B x C x T x H x W = B x 3 x T x H x W
        video_size_per_sample = 3 * frames * crop_size * crop_size * 4 / (1024 ** 3)  # Float32
        
        # Model memory (rough estimate)
        model_memory = 0.5  # GB for SNN
        
        # Total
        gpu_memory = model_memory + (video_size_per_sample * batch_size * 2)  # x2 for gradients
        ram_memory = video_size_per_sample * batch_size * config['training']['num_workers']
        
        return gpu_memory, ram_memory
    
    def validate_config(self, config: Dict) -> bool:
        """
        Validate if config will fit in available memory.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            True if config is valid
        """
        gpu_mem, ram_mem = self.estimate_memory_usage(config)
        
        if self.gpu_available and gpu_mem > self.gpu_memory_gb * 0.9:  # 90% threshold
            logger.warning(f"⚠️  Estimated GPU usage ({gpu_mem:.2f} GB) exceeds available ({self.gpu_memory_gb:.2f} GB)")
            return False
        
        if ram_mem > self.ram_gb * 0.8:  # 80% threshold
            logger.warning(f"⚠️  Estimated RAM usage ({ram_mem:.2f} GB) exceeds available ({self.ram_gb:.2f} GB)")
            return False
        
        return True


def auto_configure_training(config: Dict, force_auto: bool = True) -> Dict:
    """
    Main function to auto-configure training based on hardware.
    
    Args:
        config: Original configuration dictionary
        force_auto: If True, always auto-configure. If False, only if not manually set
        
    Returns:
        Optimized configuration
    """
    auto_config = AutoConfig()
    
    # Check if manual configuration exists
    if not force_auto and 'auto_configured' in config and config['auto_configured']:
        logger.info("Using manual configuration (auto-config disabled)")
        return config
    
    # Auto-configure
    optimized_config = auto_config.auto_configure(config)
    
    # Validate
    if not auto_config.validate_config(optimized_config):
        logger.warning("Configuration may cause memory issues. Reducing batch size...")
        # Reduce batch size by half
        optimized_config['training']['batch_size'] = max(1, optimized_config['training']['batch_size'] // 2)
        optimized_config['training']['gradient_accumulation_steps'] *= 2
    
    # Mark as auto-configured
    optimized_config['auto_configured'] = True
    
    return optimized_config
