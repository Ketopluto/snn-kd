"""
Inference script for video classification using trained SNN.
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.io import read_video
import argparse
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

from models import SNNStudent
from utils import setup_logger

logger = logging.getLogger("KD_SNN")


class VideoClassifier:
    """
    Video classifier using trained SNN.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        class_names_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize video classifier.
        
        Args:
            checkpoint_path: Path to model checkpoint
            config_path: Path to configuration file
            class_names_path: Path to class names file
            device: Device for inference
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Load class names
        self.class_names = self._load_class_names(class_names_path)
        
        # Setup transforms
        self.transform = self._setup_transforms()
        
        logger.info(f"Classifier initialized on {self.device}")
    
    def _load_model(self, checkpoint_path: str) -> nn.Module:
        """Load model from checkpoint."""
        model = SNNStudent(
            num_classes=self.config['dataset']['num_classes'],
            timesteps=self.config['model']['student']['timesteps'],
            tau=self.config['model']['student']['tau'],
            v_threshold=self.config['model']['student']['v_threshold'],
            v_reset=self.config['model']['student']['v_reset'],
            surrogate_function=self.config['model']['student']['surrogate_function'],
            alpha=self.config['model']['student']['alpha']
        )
        
        # Load weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        logger.info(f"Model loaded from {checkpoint_path}")
        logger.info(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
        logger.info(f"Best Acc: {checkpoint.get('best_acc', 'unknown')}")
        
        return model
    
    def _load_class_names(self, class_names_path: Optional[str]) -> List[str]:
        """Load class names."""
        if class_names_path and Path(class_names_path).exists():
            with open(class_names_path, 'r') as f:
                return [line.strip() for line in f]
        else:
            # Return generic class names
            return [f"Class_{i}" for i in range(self.config['dataset']['num_classes'])]
    
    def _setup_transforms(self) -> transforms.Compose:
        """Setup video transforms."""
        preproc = self.config['preprocessing']
        
        return transforms.Compose([
            transforms.Resize(preproc['resize']),
            transforms.CenterCrop(preproc['crop_size']),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(
                mean=preproc['mean'],
                std=preproc['std']
            )
        ])
    
    def preprocess_video(self, video_path: str, num_frames: int = 16) -> torch.Tensor:
        """
        Preprocess video for inference.
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to sample
            
        Returns:
            Preprocessed video tensor (1, C, T, H, W)
        """
        # Read video
        video, audio, info = read_video(video_path, pts_unit='sec')
        
        # Sample frames uniformly
        total_frames = video.shape[0]
        if total_frames < num_frames:
            # Repeat frames if video is too short
            indices = torch.linspace(0, total_frames - 1, num_frames).long()
        else:
            indices = torch.linspace(0, total_frames - 1, num_frames).long()
        
        video = video[indices]  # (T, H, W, C)
        
        # Rearrange to (T, C, H, W)
        video = video.permute(0, 3, 1, 2)
        
        # Apply transforms
        video = self.transform(video)
        
        # Add batch dimension and rearrange to (B, C, T, H, W)
        video = video.permute(1, 0, 2, 3).unsqueeze(0)
        
        return video
    
    def predict(
        self,
        video_path: str,
        top_k: int = 5
    ) -> Dict[str, any]:
        """
        Predict class for video.
        
        Args:
            video_path: Path to video file
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with predictions, probabilities, and latency
        """
        import time
        
        # Preprocess
        video = self.preprocess_video(video_path)
        video = video.to(self.device)
        
        # Inference
        start_time = time.time()
        
        with torch.no_grad():
            logits = self.model(video)
            probabilities = torch.softmax(logits, dim=1)
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        # Get top-k predictions
        top_probs, top_indices = probabilities.topk(top_k, dim=1)
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]
        
        predictions = []
        for idx, prob in zip(top_indices, top_probs):
            predictions.append({
                'class_id': int(idx),
                'class_name': self.class_names[idx],
                'probability': float(prob),
                'confidence': f"{prob * 100:.2f}%"
            })
        
        return {
            'predictions': predictions,
            'inference_time_ms': inference_time,
            'video_path': video_path
        }
    
    def batch_predict(
        self,
        video_paths: List[str],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Predict classes for multiple videos.
        
        Args:
            video_paths: List of video paths
            top_k: Number of top predictions
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for video_path in video_paths:
            try:
                result = self.predict(video_path, top_k)
                results.append(result)
                logger.info(f"Processed: {video_path}")
            except Exception as e:
                logger.error(f"Error processing {video_path}: {str(e)}")
                results.append({'error': str(e), 'video_path': video_path})
        
        return results


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description="Video Classification Inference")
    parser.add_argument('--video', type=str, required=True, help="Path to video file")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to model checkpoint")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--class-names', type=str, default=None, help="Path to class names file")
    parser.add_argument('--top-k', type=int, default=5, help="Number of top predictions")
    parser.add_argument('--device', type=str, default='cuda', help="Device for inference")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger()
    
    # Initialize classifier
    classifier = VideoClassifier(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        class_names_path=args.class_names,
        device=args.device
    )
    
    # Predict
    result = classifier.predict(args.video, top_k=args.top_k)
    
    # Display results
    print("\n" + "="*60)
    print(f"Video: {result['video_path']}")
    print(f"Inference Time: {result['inference_time_ms']:.2f} ms")
    print("="*60)
    print("\nTop Predictions:")
    print("-"*60)
    
    for i, pred in enumerate(result['predictions'], 1):
        print(f"{i}. {pred['class_name']}")
        print(f"   Confidence: {pred['confidence']}")
        print()


if __name__ == "__main__":
    main()
