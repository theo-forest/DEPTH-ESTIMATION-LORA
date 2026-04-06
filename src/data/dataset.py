"""
Dataset implementation for RGB-D data
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, Callable, List
from pathlib import Path


class DepthDataset(Dataset):
    """
    Dataset for loading RGB images and corresponding depth maps.
    
    Args:
        rgb_paths: List of paths to RGB images
        depth_paths: List of paths to depth maps (.npy files)
        transform: Optional transform function to apply to both RGB and depth
    """
    
    def __init__(
        self,
        rgb_paths: List[str],
        depth_paths: List[str],
        transform: Optional[Callable] = None,
        max_depth: float = 10.0
    ):
        assert len(rgb_paths) == len(depth_paths), \
            f"Mismatch: {len(rgb_paths)} RGB images vs {len(depth_paths)} depth maps"
        
        self.rgb_paths = rgb_paths
        self.depth_paths = depth_paths
        self.transform = transform
        self.max_depth = max_depth
        
        # Validate that all files exist
        self._validate_files()
    
    def _validate_files(self):
        """Validate that all files exist"""
        for rgb_path, depth_path in zip(self.rgb_paths, self.depth_paths):
            if not os.path.exists(rgb_path):
                raise FileNotFoundError(f"RGB image not found: {rgb_path}")
            if not os.path.exists(depth_path):
                raise FileNotFoundError(f"Depth map not found: {depth_path}")
    
    def __len__(self) -> int:
        return len(self.rgb_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return RGB image and depth map at index idx
        
        Returns:
            rgb_tensor: (3, H, W) normalized RGB image
            depth_tensor: (1, H, W) depth map
        """
        try:
            # Load RGB image
            rgb_image = cv2.imread(self.rgb_paths[idx])
            if rgb_image is None:
                raise ValueError(f"Failed to load image: {self.rgb_paths[idx]}")
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
            
            # Load depth map
            depth_data = np.load(self.depth_paths[idx])
            
            # Handle different depth data formats
            if depth_data.ndim == 3:
                # If XYZ point cloud, extract Z channel
                depth_map = depth_data[:, :, 2]
            elif depth_data.ndim == 2:
                # Already a depth map
                depth_map = depth_data
            else:
                raise ValueError(f"Unexpected depth data shape: {depth_data.shape}")
            
            # Apply transformations
            if self.transform:
                rgb_image, depth_map = self.transform(rgb_image, depth_map)
            
            # Convert to tensors
            rgb_tensor = torch.from_numpy(rgb_image).permute(2, 0, 1).float()
            depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).float()
            
            return rgb_tensor, depth_tensor
            
        except Exception as e:
            raise RuntimeError(
                f"Error loading sample {idx} "
                f"(RGB: {self.rgb_paths[idx]}, Depth: {self.depth_paths[idx]}): {str(e)}"
            )


def load_dataset_paths(
    base_dir: str,
    images_subdir: str = "images",
    depth_subdir: str = "depth",
    image_ext: str = "*.png"
) -> Tuple[List[str], List[str]]:
    """
    Load and match RGB and depth file paths from dataset directory.
    
    Args:
        base_dir: Base directory containing the dataset
        images_subdir: Subdirectory name for RGB images
        depth_subdir: Subdirectory name for depth maps
        image_ext: Image file extension pattern
        
    Returns:
        Tuple of (rgb_paths, depth_paths) sorted lists
    """
    from glob import glob
    
    base_path = Path(base_dir)
    images_dir = base_path / images_subdir
    depth_dir = base_path / depth_subdir
    
    # Check directories exist
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"Depth directory not found: {depth_dir}")
    
    # Get sorted file lists
    rgb_files = sorted(glob(str(images_dir / image_ext)))
    depth_files = sorted(glob(str(depth_dir / "*.npy")))
    
    if len(rgb_files) == 0:
        raise ValueError(f"No RGB images found in {images_dir}")
    if len(depth_files) == 0:
        raise ValueError(f"No depth maps found in {depth_dir}")
    
    # Verify matching pairs
    if len(rgb_files) != len(depth_files):
        print(f"⚠️  Warning: {len(rgb_files)} RGB images but {len(depth_files)} depth maps")
        # Try to match by filename
        rgb_files, depth_files = _match_files_by_name(rgb_files, depth_files)
    
    print(f"✅ Found {len(rgb_files)} matching RGB-Depth pairs")
    
    return rgb_files, depth_files


def _match_files_by_name(
    rgb_files: List[str],
    depth_files: List[str]
) -> Tuple[List[str], List[str]]:
    """
    Match RGB and depth files by their base names.
    """
    from pathlib import Path
    
    # Create mapping of base names to full paths
    rgb_dict = {Path(f).stem: f for f in rgb_files}
    depth_dict = {Path(f).stem: f for f in depth_files}
    
    # Find common base names
    common_names = sorted(set(rgb_dict.keys()) & set(depth_dict.keys()))
    
    if not common_names:
        raise ValueError("No matching RGB-Depth pairs found by filename")
    
    matched_rgb = [rgb_dict[name] for name in common_names]
    matched_depth = [depth_dict[name] for name in common_names]
    
    return matched_rgb, matched_depth
