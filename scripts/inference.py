"""
Inference script for single images or batches
"""

import os
import sys
import argparse
import yaml
import torch
import cv2
import numpy as np
from pathlib import Path
from glob import glob

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_model
from src.data import create_val_transform
from src.utils import visualize_prediction, colorize_depth


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def preprocess_image(image_path: str, transform, config: dict):
    """Load and preprocess image"""
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Create dummy depth map for transform
    dummy_depth = np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.float32)
    
    # Apply transform
    img_transformed, _ = transform(img_rgb, dummy_depth)
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_transformed).permute(2, 0, 1).float()
    
    return img_tensor, img_rgb


def inference(args):
    """Run inference on images"""
    # Load configuration
    print("⚙️  Loading configuration...")
    config = load_config(args.config)
    
    # Load model
    print("🤖 Loading model...")
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = create_model(config, device=device)
    
    # Load checkpoint
    print(f"📥 Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get image paths
    if os.path.isdir(args.input):
        image_paths = sorted(glob(os.path.join(args.input, '*.png')) + 
                           glob(os.path.join(args.input, '*.jpg')))
    else:
        image_paths = [args.input]
    
    if not image_paths:
        raise ValueError(f"No images found in {args.input}")
    
    print(f"📸 Found {len(image_paths)} images")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create transform
    transform = create_val_transform(config)
    
    # Process images
    print("\n🔮 Running inference...")
    with torch.no_grad():
        for img_path in image_paths:
            print(f"  Processing: {Path(img_path).name}")
            
            # Preprocess
            img_tensor, img_rgb = preprocess_image(img_path, transform, config)
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            # Predict
            pred_depth = model(img_tensor)
            pred_depth = pred_depth[0, 0].cpu().numpy()
            
            # Save results
            base_name = Path(img_path).stem
            
            # Save depth map as numpy array
            depth_save_path = output_dir / f"{base_name}_depth.npy"
            np.save(depth_save_path, pred_depth)
            
            # Save colorized depth map
            depth_colored = colorize_depth(pred_depth)
            depth_img_path = output_dir / f"{base_name}_depth.png"
            cv2.imwrite(str(depth_img_path), cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR))
            
            # Save visualization
            if args.save_vis:
                vis_path = output_dir / f"{base_name}_visualization.png"
                visualize_prediction(
                    img_rgb,
                    pred_depth,
                    save_path=str(vis_path),
                    title=f"Prediction: {base_name}"
                )
            
            print(f"    ✓ Saved to {output_dir}")
    
    print(f"\n✅ Inference completed! Results saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference with Depth Anything V2 LoRA model')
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
        '--input',
        type=str,
        required=True,
        help='Path to input image or directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/inference',
        help='Directory to save results'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--save-vis',
        action='store_true',
        help='Save visualization images'
    )
    
    args = parser.parse_args()
    inference(args)
