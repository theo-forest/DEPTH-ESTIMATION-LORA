"""
Data augmentation and preprocessing transforms
"""

import cv2
import numpy as np
import random
from typing import Tuple


class DepthTransform:
    """
    Applies transformations to RGB-Depth pairs.
    Ensures both modalities receive consistent geometric transforms.
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (518, 518),
        normalize_rgb: bool = True,
        rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_depth: float = 10.0,
        horizontal_flip: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 0.0
    ):
        """
        Args:
            target_size: (height, width) to resize images
            normalize_rgb: Whether to normalize RGB with ImageNet stats
            rgb_mean: Mean for RGB normalization
            rgb_std: Std for RGB normalization
            max_depth: Maximum depth value for normalization
            horizontal_flip: Probability of horizontal flip (0.0 to 1.0)
            brightness: Max brightness adjustment factor
            contrast: Max contrast adjustment factor
        """
        self.target_size = target_size
        self.normalize_rgb = normalize_rgb
        self.rgb_mean = np.array(rgb_mean, dtype=np.float32)
        self.rgb_std = np.array(rgb_std, dtype=np.float32)
        self.max_depth = max_depth
        self.horizontal_flip = horizontal_flip
        self.brightness = brightness
        self.contrast = contrast
    
    def __call__(
        self,
        rgb_image: np.ndarray,
        depth_map: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply transformations to RGB image and depth map.
        
        Args:
            rgb_image: (H, W, 3) RGB image
            depth_map: (H, W) depth map
            
        Returns:
            Transformed (rgb_image, depth_map)
        """
        # Resize
        rgb_image = cv2.resize(
            rgb_image,
            self.target_size,
            interpolation=cv2.INTER_LINEAR
        )
        depth_map = cv2.resize(
            depth_map,
            self.target_size,
            interpolation=cv2.INTER_NEAREST  # Use nearest for depth!
        )
        
        # Random horizontal flip
        if random.random() < self.horizontal_flip:
            rgb_image = np.fliplr(rgb_image).copy()
            depth_map = np.fliplr(depth_map).copy()
        
        # Color augmentation (only on RGB)
        if self.brightness > 0 or self.contrast > 0:
            rgb_image = self._color_augmentation(rgb_image)
        
        # Normalize RGB
        rgb_image = rgb_image.astype(np.float32) / 255.0
        if self.normalize_rgb:
            rgb_image = (rgb_image - self.rgb_mean) / self.rgb_std
        
        # Process depth map
        depth_map = self._process_depth(depth_map)
        
        return rgb_image, depth_map
    
    def _color_augmentation(self, rgb_image: np.ndarray) -> np.ndarray:
        """Apply random brightness and contrast adjustments"""
        rgb_image = rgb_image.astype(np.float32)
        
        # Random brightness
        if self.brightness > 0:
            brightness_factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            rgb_image = rgb_image * brightness_factor
        
        # Random contrast
        if self.contrast > 0:
            contrast_factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            mean = rgb_image.mean(axis=(0, 1), keepdims=True)
            rgb_image = (rgb_image - mean) * contrast_factor + mean
        
        # Clip to valid range
        rgb_image = np.clip(rgb_image, 0, 255)
        
        return rgb_image.astype(np.uint8)
    
    def _process_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """Process depth map: handle invalid values and normalize"""
        depth_map = depth_map.astype(np.float32)
        
        # Handle invalid/negative depths
        depth_map[depth_map < 0] = 0
        depth_map[np.isnan(depth_map)] = 0
        depth_map[np.isinf(depth_map)] = 0
        
        # Optional: normalize by max depth
        # Uncomment if you want normalized depth values
        # depth_map = depth_map / self.max_depth
        # depth_map = np.clip(depth_map, 0, 1)
        
        return depth_map


def create_train_transform(config: dict) -> DepthTransform:
    """Create transform for training data with augmentation"""
    aug_config = config.get('augmentation', {})
    preproc_config = config.get('preprocessing', {})
    
    return DepthTransform(
        target_size=tuple(preproc_config.get('target_size', [518, 518])),
        normalize_rgb=True,
        rgb_mean=tuple(preproc_config.get('normalize_rgb', {}).get('mean', [0.485, 0.456, 0.406])),
        rgb_std=tuple(preproc_config.get('normalize_rgb', {}).get('std', [0.229, 0.224, 0.225])),
        max_depth=preproc_config.get('depth_max', 10.0),
        horizontal_flip=aug_config.get('horizontal_flip', 0.0) if aug_config.get('enabled', False) else 0.0,
        brightness=aug_config.get('brightness', 0.0) if aug_config.get('enabled', False) else 0.0,
        contrast=aug_config.get('contrast', 0.0) if aug_config.get('enabled', False) else 0.0
    )


def create_val_transform(config: dict) -> DepthTransform:
    """Create transform for validation data (no augmentation)"""
    preproc_config = config.get('preprocessing', {})
    
    return DepthTransform(
        target_size=tuple(preproc_config.get('target_size', [518, 518])),
        normalize_rgb=True,
        rgb_mean=tuple(preproc_config.get('normalize_rgb', {}).get('mean', [0.485, 0.456, 0.406])),
        rgb_std=tuple(preproc_config.get('normalize_rgb', {}).get('std', [0.229, 0.224, 0.225])),
        max_depth=preproc_config.get('depth_max', 10.0),
        horizontal_flip=0.0,
        brightness=0.0,
        contrast=0.0
    )
