"""
Trainer class for depth estimation with LoRA
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Optional, Any
from pathlib import Path

from .metrics import compute_depth_metrics, MetricsTracker


class Trainer:
    """
    Trainer for depth estimation model with LoRA.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler] = None,
        config: Dict[str, Any] = None,
        device: str = 'cuda',
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs'
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            config: Configuration dictionary
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for logs
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config or {}
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Configuration
        training_config = self.config.get('training', {})
        self.max_grad_norm = training_config.get('max_grad_norm', 1.0)
        self.log_every = self.config.get('logging', {}).get('log_every', 10)
        self.save_every = training_config.get('save_every', 5)
        self.save_best_only = training_config.get('save_best_only', True)
        
        # Early stopping
        early_stop_config = training_config.get('early_stopping', {})
        self.early_stopping_enabled = early_stop_config.get('enabled', True)
        self.early_stopping_patience = early_stop_config.get('patience', 10)
        self.early_stopping_min_delta = early_stop_config.get('min_delta', 0.001)
        
        # Mixed precision
        self.use_amp = self.config.get('mixed_precision', False)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Metrics
        metric_names = self.config.get('metrics', ['abs_rel', 'rmse', 'delta1'])
        self.train_metrics = MetricsTracker(metric_names)
        self.val_metrics = MetricsTracker(metric_names)
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        self.train_metrics.reset()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                predictions = self.model(images)
                loss = self.criterion(predictions, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            
            with torch.no_grad():
                batch_metrics = compute_depth_metrics(predictions, targets)
                self.train_metrics.update(batch_metrics)
            
            # Logging
            if (batch_idx + 1) % self.log_every == 0:
                self.writer.add_scalar('train/batch_loss', loss.item(), self.global_step)
                current_lr = self.optimizer.param_groups[0]['lr']
                self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
            
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()
        total_loss = 0.0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]")
        
        for images, targets in pbar:
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                predictions = self.model(images)
                loss = self.criterion(predictions, targets)
            
            total_loss += loss.item()
            
            # Compute metrics
            batch_metrics = compute_depth_metrics(predictions, targets)
            self.val_metrics.update(batch_metrics)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.val_metrics.compute()
        metrics['loss'] = avg_loss
        
        return metrics
    
    def train(self, num_epochs: int):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\n🚀 Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}\n")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            train_metrics = self.train_metrics.compute()
            
            # Validate
            val_metrics = self.validate()
            val_loss = val_metrics['loss']
            
            # Log epoch metrics
            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
            
            for metric_name, value in train_metrics.items():
                if not torch.isnan(torch.tensor(value)):
                    self.writer.add_scalar(f'epoch/train_{metric_name}', value, epoch)
            
            for metric_name, value in val_metrics.items():
                if metric_name != 'loss' and not torch.isnan(torch.tensor(value)):
                    self.writer.add_scalar(f'epoch/val_{metric_name}', value, epoch)
            
            # Print summary
            print(f"\n📊 Epoch {epoch + 1}/{num_epochs} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  Val AbsRel: {val_metrics.get('abs_rel', 0):.4f} | "
                  f"Val RMSE: {val_metrics.get('rmse', 0):.4f} | "
                  f"Val δ1: {val_metrics.get('delta1', 0):.4f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if not self.save_best_only or is_best:
                self.save_checkpoint(is_best=is_best)
            
            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(epoch=epoch)
            
            # Early stopping
            if self.early_stopping_enabled and self.patience_counter >= self.early_stopping_patience:
                print(f"\n⚠️  Early stopping triggered after {epoch + 1} epochs")
                print(f"Best validation loss: {self.best_val_loss:.4f}")
                break
        
        print("\n✅ Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        self.writer.close()
    
    def save_checkpoint(self, is_best: bool = False, epoch: Optional[int] = None):
        """
        Save model checkpoint.
        
        Args:
            is_best: Whether this is the best model so far
            epoch: Epoch number (for periodic saves)
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if is_best:
            path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, path)
            print(f"💾 Saved best model to {path}")
            
            # Also save LoRA weights separately
            if hasattr(self.model, 'save_lora_weights'):
                lora_path = self.checkpoint_dir / 'best_lora'
                self.model.save_lora_weights(str(lora_path))
        
        if epoch is not None:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch + 1}.pth'
            torch.save(checkpoint, path)
            print(f"💾 Saved checkpoint to {path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"✅ Loaded checkpoint from {checkpoint_path}")
        print(f"   Resuming from epoch {self.current_epoch + 1}")
