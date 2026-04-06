"""
Main training script for Depth Anything V2 with LoRA
"""

import os
import sys
import argparse
import yaml
import torch
import random
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data import load_dataset_paths, DepthDataset, create_train_transform, create_val_transform
from src.models import create_model, create_loss_function
from src.training import Trainer
from src.utils import setup_logger


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if seed is not None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_dataloaders(config: dict):
    """Create training, validation, and test dataloaders"""
    data_config = config['data']
    training_config = config['training']
    
    # Load dataset paths
    print("📂 Loading dataset...")
    rgb_paths, depth_paths = load_dataset_paths(
        base_dir=data_config['base_dir'],
        images_subdir=data_config['images_dir'],
        depth_subdir=data_config['depth_dir']
    )
    
    # Create transforms
    train_transform = create_train_transform(config)
    val_transform = create_val_transform(config)
    
    # Create full dataset
    full_dataset = DepthDataset(
        rgb_paths=rgb_paths,
        depth_paths=depth_paths,
        transform=None,  # Will apply transform in split datasets
        max_depth=config['preprocessing']['depth_max']
    )
    
    # Split into train/val/test (70/15/15)
    total_size = len(full_dataset)
    train_size = int(total_size * 0.70)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(config.get('seed', 42))
    )
    
    # Apply transforms
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform  # Same as val
    
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Save test indices for later evaluation
    test_indices_path = Path(training_config['checkpoint_dir']) / 'test_indices.txt'
    test_indices_path.parent.mkdir(parents=True, exist_ok=True)
    with open(test_indices_path, 'w') as f:
        f.write('\n'.join(map(str, test_dataset.indices)))
    print(f"  💾 Test indices saved to {test_indices_path}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config['batch_size'],
        shuffle=True,
        num_workers=training_config['num_workers'],
        pin_memory=training_config.get('pin_memory', True),
        persistent_workers=training_config.get('persistent_workers', False) and training_config['num_workers'] > 0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config['batch_size'],
        shuffle=False,
        num_workers=training_config['num_workers'],
        pin_memory=training_config.get('pin_memory', True),
        persistent_workers=training_config.get('persistent_workers', False) and training_config['num_workers'] > 0
    )
    
    # Note: test_loader is NOT returned - it's only used in evaluate.py
    # This ensures test set is never seen during training
    
    return train_loader, val_loader


def main(args):
    """Main training function"""
    # Load configuration
    print("⚙️  Loading configuration...")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.device:
        config['device'] = args.device
    
    # Set random seed
    seed = config.get('seed', 42)
    if seed is not None:
        set_seed(seed)
        print(f"🎲 Random seed set to {seed}")
    
    # Setup logger
    log_dir = Path(config['logging']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_file=str(log_dir / 'training.log'))
    logger.info("Starting training...")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(config)
    
    # Create model
    print("\n🤖 Creating model...")
    device = config.get('device', 'cuda')
    model = create_model(config, device=device)
    
    # Create loss function
    print("📉 Creating loss function...")
    criterion = create_loss_function(config)
    
    # Create optimizer
    print("⚡ Creating optimizer...")
    training_config = config['training']
    optimizer = AdamW(
        model.parameters(),
        lr=training_config['learning_rate'],
        weight_decay=training_config.get('weight_decay', 0.01)
    )
    
    # Create scheduler
    scheduler = None
    if training_config.get('scheduler') == 'onecycle':
        total_steps = len(train_loader) * training_config['num_epochs']
        scheduler = OneCycleLR(
            optimizer,
            max_lr=training_config['learning_rate'],
            total_steps=total_steps
        )
        print("📊 Using OneCycleLR scheduler")
    
    # Create trainer
    print("\n🏋️  Creating trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
        checkpoint_dir=training_config['checkpoint_dir'],
        log_dir=config['logging']['log_dir']
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"📥 Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    num_epochs = training_config['num_epochs']
    trainer.train(num_epochs)
    
    print("\n✅ Training completed successfully!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Depth Anything V2 with LoRA')
    parser.add_argument(
        '--config',
        type=str,
        default='config/training_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs (overrides config)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size (overrides config)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Learning rate (overrides config)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu, overrides config)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    args = parser.parse_args()
    main(args)
