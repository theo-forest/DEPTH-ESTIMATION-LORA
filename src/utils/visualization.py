"""
Visualization utilities for depth maps
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from pathlib import Path
from typing import Optional, Tuple


def colorize_depth(
    depth: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = 'turbo'
) -> np.ndarray:
    """
    Colorize depth map for visualization.
    
    Args:
        depth: Depth map (H, W)
        vmin: Minimum depth value for colormap
        vmax: Maximum depth value for colormap
        cmap: Colormap name
        
    Returns:
        Colorized depth map (H, W, 3) in RGB
    """
    # Handle invalid values
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize
    if vmin is None:
        vmin = depth[depth > 0].min() if (depth > 0).any() else 0
    if vmax is None:
        vmax = depth.max()
    
    if vmax > vmin:
        depth_normalized = (depth - vmin) / (vmax - vmin)
    else:
        depth_normalized = np.zeros_like(depth)
    
    depth_normalized = np.clip(depth_normalized, 0, 1)
    
    # Apply colormap
    colormap = cm.get_cmap(cmap)
    depth_colored = colormap(depth_normalized)[:, :, :3]  # Remove alpha channel
    
    # Convert to uint8
    depth_colored = (depth_colored * 255).astype(np.uint8)
    
    return depth_colored


def visualize_prediction(
    rgb: np.ndarray,
    pred_depth: np.ndarray,
    gt_depth: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    title: str = "Depth Prediction"
) -> np.ndarray:
    """
    Visualize RGB image with predicted and ground truth depth.
    
    Args:
        rgb: RGB image (H, W, 3)
        pred_depth: Predicted depth map (H, W)
        gt_depth: Ground truth depth map (H, W), optional
        save_path: Path to save visualization
        title: Plot title
        
    Returns:
        Visualization image as numpy array
    """
    num_cols = 3 if gt_depth is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 5))
    
    if num_cols == 2:
        axes = [axes[0], axes[1]]
    
    # RGB image
    axes[0].imshow(rgb)
    axes[0].set_title('RGB Image')
    axes[0].axis('off')
    
    # Predicted depth
    pred_colored = colorize_depth(pred_depth)
    axes[1].imshow(pred_colored)
    axes[1].set_title('Predicted Depth')
    axes[1].axis('off')
    
    # Ground truth depth
    if gt_depth is not None:
        gt_colored = colorize_depth(gt_depth)
        axes[2].imshow(gt_colored)
        axes[2].set_title('Ground Truth Depth')
        axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    # Convert to numpy array
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    
    return img


def create_comparison_grid(
    images: list,
    predictions: list,
    ground_truths: list,
    save_path: str,
    max_images: int = 4
):
    """
    Create a grid comparing multiple predictions.
    
    Args:
        images: List of RGB images
        predictions: List of predicted depth maps
        ground_truths: List of ground truth depth maps
        save_path: Path to save grid
        max_images: Maximum number of images to show
    """
    n = min(len(images), max_images)
    
    fig, axes = plt.subplots(n, 3, figsize=(15, 5 * n))
    
    if n == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n):
        # RGB
        axes[i, 0].imshow(images[i])
        axes[i, 0].set_title(f'Sample {i+1}: RGB')
        axes[i, 0].axis('off')
        
        # Prediction
        pred_colored = colorize_depth(predictions[i])
        axes[i, 1].imshow(pred_colored)
        axes[i, 1].set_title(f'Sample {i+1}: Prediction')
        axes[i, 1].axis('off')
        
        # Ground truth
        gt_colored = colorize_depth(ground_truths[i])
        axes[i, 2].imshow(gt_colored)
        axes[i, 2].set_title(f'Sample {i+1}: Ground Truth')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved comparison grid to {save_path}")


def plot_metrics_history(
    metrics_history: dict,
    save_path: str
):
    """
    Plot training metrics history.
    
    Args:
        metrics_history: Dictionary of metric lists
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    metric_names = list(metrics_history.keys())[:4]
    
    for idx, metric_name in enumerate(metric_names):
        if metric_name in metrics_history:
            values = metrics_history[metric_name]
            axes[idx].plot(values)
            axes[idx].set_title(metric_name.replace('_', ' ').title())
            axes[idx].set_xlabel('Epoch')
            axes[idx].set_ylabel('Value')
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved metrics plot to {save_path}")
