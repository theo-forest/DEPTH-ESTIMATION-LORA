"""
Evaluation metrics for depth estimation
"""

import torch
import numpy as np
from typing import Dict


def compute_depth_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor = None
) -> Dict[str, float]:
    """
    Compute standard depth estimation metrics.
    
    Args:
        pred: Predicted depth map (B, H, W) or (B, 1, H, W)
        target: Ground truth depth map (B, H, W) or (B, 1, H, W)
        mask: Optional mask for valid pixels (B, H, W) or (B, 1, H, W)
        
    Returns:
        Dictionary of metrics
    """
    # Squeeze channel dimension if present
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)
    
    # Create mask for valid depth values
    if mask is None:
        mask = target > 0
    else:
        if mask.dim() == 4:
            mask = mask.squeeze(1)
        mask = mask.bool() & (target > 0)
    
    # Filter valid pixels
    pred = pred[mask]
    target = target[mask]
    
    if pred.numel() == 0:
        return {
            'abs_rel': np.nan,
            'sq_rel': np.nan,
            'rmse': np.nan,
            'rmse_log': np.nan,
            'delta1': np.nan,
            'delta2': np.nan,
            'delta3': np.nan
        }
    
    # Clamp predictions to avoid numerical issues
    pred = torch.clamp(pred, min=1e-3)
    target = torch.clamp(target, min=1e-3)
    
    # Absolute Relative Error
    abs_rel = torch.mean(torch.abs(pred - target) / target).item()
    
    # Squared Relative Error
    sq_rel = torch.mean(((pred - target) ** 2) / target).item()
    
    # Root Mean Square Error
    rmse = torch.sqrt(torch.mean((pred - target) ** 2)).item()
    
    # RMSE (log)
    rmse_log = torch.sqrt(torch.mean((torch.log(pred) - torch.log(target)) ** 2)).item()
    
    # Threshold accuracies
    max_ratio = torch.max(target / pred, pred / target)
    delta1 = torch.mean((max_ratio < 1.25).float()).item()
    delta2 = torch.mean((max_ratio < 1.25 ** 2).float()).item()
    delta3 = torch.mean((max_ratio < 1.25 ** 3).float()).item()
    
    return {
        'abs_rel': abs_rel,
        'sq_rel': sq_rel,
        'rmse': rmse,
        'rmse_log': rmse_log,
        'delta1': delta1,
        'delta2': delta2,
        'delta3': delta3
    }


class MetricsTracker:
    """
    Track and aggregate metrics over multiple batches.
    """
    
    def __init__(self, metric_names: list = None):
        """
        Args:
            metric_names: List of metric names to track
        """
        if metric_names is None:
            metric_names = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'delta1', 'delta2', 'delta3']
        
        self.metric_names = metric_names
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {name: [] for name in self.metric_names}
        self.count = 0
    
    def update(self, metrics: Dict[str, float]):
        """
        Update metrics with new values.
        
        Args:
            metrics: Dictionary of metric values
        """
        for name in self.metric_names:
            if name in metrics and not np.isnan(metrics[name]):
                self.metrics[name].append(metrics[name])
        self.count += 1
    
    def compute(self) -> Dict[str, float]:
        """
        Compute average metrics.
        
        Returns:
            Dictionary of averaged metrics
        """
        avg_metrics = {}
        for name in self.metric_names:
            if len(self.metrics[name]) > 0:
                avg_metrics[name] = np.mean(self.metrics[name])
            else:
                avg_metrics[name] = np.nan
        
        return avg_metrics
    
    def get_summary_string(self) -> str:
        """
        Get a formatted string summary of metrics.
        
        Returns:
            Formatted string
        """
        metrics = self.compute()
        lines = []
        for name, value in metrics.items():
            if not np.isnan(value):
                lines.append(f"{name:10s}: {value:.4f}")
        return "\n".join(lines)
