"""
Evaluation script for trained model
"""

import os
import sys
import argparse
import yaml
import torch
import json
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data import load_dataset_paths, DepthDataset, create_val_transform
from src.models import create_model
from src.training import compute_depth_metrics, MetricsTracker
from src.utils import create_comparison_grid, colorize_depth


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def evaluate(args):
    """Evaluate trained model on TEST set"""
    # Load configuration
    print("⚙️  Loading configuration...")
    config = load_config(args.config)
    
    # Load dataset
    print("📂 Loading dataset...")
    data_config = config['data']
    rgb_paths, depth_paths = load_dataset_paths(
        base_dir=data_config['base_dir'],
        images_subdir=data_config['images_dir'],
        depth_subdir=data_config['depth_dir']
    )
    
    # Create full dataset
    val_transform = create_val_transform(config)
    full_dataset = DepthDataset(
        rgb_paths=rgb_paths,
        depth_paths=depth_paths,
        transform=val_transform,
        max_depth=config['preprocessing']['depth_max']
    )
    
    # Load test indices (saved during training)
    test_indices_path = Path(config['training']['checkpoint_dir']) / 'test_indices.txt'
    if test_indices_path.exists():
        print(f"📋 Loading test indices from {test_indices_path}")
        with open(test_indices_path, 'r') as f:
            test_indices = [int(line.strip()) for line in f]
        
        # Create subset with test indices
        from torch.utils.data import Subset
        dataset = Subset(full_dataset, test_indices)
        print(f"  ✅ Using TEST set: {len(dataset)} samples")
    else:
        print(f"  ⚠️  Test indices not found, using full dataset")
        dataset = full_dataset
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"  Evaluation samples: {len(dataset)}")
    
    # Load model
    print("\n🤖 Loading model...")
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = create_model(config, device=device)
    
    # Load checkpoint
    print(f"📥 Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Evaluate
    print("\n📊 Evaluating...")
    metric_names = config.get('metrics', ['abs_rel', 'rmse', 'delta1', 'delta2', 'delta3'])
    metrics_tracker = MetricsTracker(metric_names)
    
    # For visualization
    sample_images = []
    sample_predictions = []
    sample_ground_truths = []
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="Evaluating")):
            images = images.to(device)
            targets = targets.to(device)
            
            # Predict
            predictions = model(images)
            
            # Compute metrics
            batch_metrics = compute_depth_metrics(predictions, targets)
            metrics_tracker.update(batch_metrics)
            
            # Save samples for visualization
            if len(sample_images) < args.num_vis_samples:
                for i in range(min(images.size(0), args.num_vis_samples - len(sample_images))):
                    # Denormalize RGB
                    rgb_mean = np.array(config['preprocessing']['normalize_rgb']['mean'])
                    rgb_std = np.array(config['preprocessing']['normalize_rgb']['std'])
                    
                    img = images[i].cpu().numpy().transpose(1, 2, 0)
                    img = img * rgb_std + rgb_mean
                    img = np.clip(img * 255, 0, 255).astype(np.uint8)
                    
                    pred = predictions[i, 0].cpu().numpy()
                    gt = targets[i, 0].cpu().numpy()
                    
                    sample_images.append(img)
                    sample_predictions.append(pred)
                    sample_ground_truths.append(gt)
    
    # Compute final metrics
    final_metrics = metrics_tracker.compute()
    
    # Print results
    print("\n" + "="*50)
    print("📈 EVALUATION RESULTS")
    print("="*50)
    for metric_name, value in final_metrics.items():
        if not np.isnan(value):
            print(f"{metric_name:12s}: {value:.4f}")
    print("="*50)
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    print(f"\n💾 Results saved to {results_path}")
    
    # Create visualizations
    if sample_images:
        print("\n🎨 Creating visualizations...")
        vis_path = output_dir / 'comparison_grid.png'
        create_comparison_grid(
            sample_images,
            sample_predictions,
            sample_ground_truths,
            str(vis_path),
            max_images=args.num_vis_samples
        )
    
    print("\n✅ Evaluation completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Depth Anything V2 LoRA model')
    parser.add_argument(
        '--config',
        type=str,
        default='config/training_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/evaluation',
        help='Directory to save evaluation results'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=4,
        help='Batch size for evaluation'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--num-vis-samples',
        type=int,
        default=4,
        help='Number of samples to visualize'
    )
    
    args = parser.parse_args()
    evaluate(args)
