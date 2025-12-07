"""
Logging utilities for training and evaluation.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from torch.utils.tensorboard import SummaryWriter


def setup_logger(
    name: str = "KD_SNN",
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logger with console and file handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (if None, only console logging)
        level: Logging level
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_tensorboard_writer(log_dir: str, comment: str = "") -> SummaryWriter:
    """
    Create TensorBoard writer.
    
    Args:
        log_dir: Directory for TensorBoard logs
        comment: Optional comment to append to run name
        
    Returns:
        TensorBoard SummaryWriter instance
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    return SummaryWriter(log_dir=str(log_path), comment=comment)
