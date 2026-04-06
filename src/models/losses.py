"""
Loss functions for depth estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BerHuLoss(nn.Module):
    """
    Reverse Huber (BerHu) Loss for depth estimation.
    Combines L1 loss for small errors and L2 loss for large errors.
    
    Args:
        c: Threshold parameter (default: 0.2)
    """
    
    def __init__(self, c: float = 0.2):
        super().__init__()
        self.c = c
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted depth map (B, 1, H, W) or (B, H, W)
            target: Ground truth depth map (B, 1, H, W) or (B, H, W)
            
        Returns:
            BerHu loss value
        """
        # Create mask for valid depth values (> 0)
        mask = (target > 0).float()
        
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # Filter predictions and targets
        pred = pred * mask
        target = target * mask
        
        # Compute absolute difference
        diff = torch.abs(pred - target)
        
        # Determine threshold
        delta = self.c * torch.max(diff.detach())
        
        # BerHu loss: L1 for errors <= delta, L2 for errors > delta
        # FIXED: Was inverted before!
        loss_l1 = diff[diff <= delta]
        loss_l2 = (diff[diff > delta] ** 2 + delta ** 2) / (2 * delta)
        
        # Combine losses
        total_loss = (loss_l1.sum() + loss_l2.sum()) / mask.sum()
        
        return total_loss


class ScaleInvariantLoss(nn.Module):
    """
    Scale-Invariant Loss for depth estimation.
    Encourages predictions to be correct up to a global scale factor.
    
    Args:
        lambda_: Weight for the variance term (default: 0.5)
    """
    
    def __init__(self, lambda_: float = 0.5):
        super().__init__()
        self.lambda_ = lambda_
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted depth map (B, 1, H, W) or (B, H, W)
            target: Ground truth depth map (B, 1, H, W) or (B, H, W)
            
        Returns:
            Scale-invariant loss value
        """
        # Create mask for valid depth values
        mask = (target > 0).float()
        
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # Compute log difference
        pred = torch.clamp(pred, min=1e-3)  # Avoid log(0)
        target = torch.clamp(target, min=1e-3)
        
        log_diff = torch.log(pred) - torch.log(target)
        log_diff = log_diff * mask
        
        # Compute loss
        n = mask.sum()
        loss = (log_diff ** 2).sum() / n - self.lambda_ * (log_diff.sum() ** 2) / (n ** 2)
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combination of multiple loss functions.
    
    Args:
        berhu_weight: Weight for BerHu loss
        silog_weight: Weight for scale-invariant loss
        l1_weight: Weight for L1 loss
    """
    
    def __init__(
        self,
        berhu_weight: float = 1.0,
        silog_weight: float = 0.0,
        l1_weight: float = 0.0,
        berhu_c: float = 0.2
    ):
        super().__init__()
        self.berhu_weight = berhu_weight
        self.silog_weight = silog_weight
        self.l1_weight = l1_weight
        
        self.berhu = BerHuLoss(c=berhu_c) if berhu_weight > 0 else None
        self.silog = ScaleInvariantLoss() if silog_weight > 0 else None
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred: Predicted depth map
            target: Ground truth depth map
            
        Returns:
            Combined loss value
        """
        total_loss = 0.0
        
        if self.berhu is not None and self.berhu_weight > 0:
            total_loss += self.berhu_weight * self.berhu(pred, target)
        
        if self.silog is not None and self.silog_weight > 0:
            total_loss += self.silog_weight * self.silog(pred, target)
        
        if self.l1_weight > 0:
            mask = (target > 0).float()
            if mask.sum() > 0:
                l1_loss = F.l1_loss(pred * mask, target * mask, reduction='sum') / mask.sum()
                total_loss += self.l1_weight * l1_loss
        
        return total_loss


def create_loss_function(config: dict) -> nn.Module:
    """
    Create loss function from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Loss function module
    """
    loss_config = config.get('loss', {})
    loss_type = loss_config.get('type', 'berhu').lower()
    
    if loss_type == 'berhu':
        return BerHuLoss(c=loss_config.get('berhu_c', 0.2))
    elif loss_type == 'silog':
        return ScaleInvariantLoss()
    elif loss_type == 'l1':
        return nn.L1Loss()
    elif loss_type == 'mse':
        return nn.MSELoss()
    elif loss_type == 'combined':
        return CombinedLoss(
            berhu_weight=loss_config.get('berhu_weight', 1.0),
            silog_weight=loss_config.get('silog_weight', 0.0),
            l1_weight=loss_config.get('l1_weight', 0.0),
            berhu_c=loss_config.get('berhu_c', 0.2)
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
