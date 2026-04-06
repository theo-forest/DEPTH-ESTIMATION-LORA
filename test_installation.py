"""
Quick test script to verify the installation and setup
"""

import sys
import os
from pathlib import Path

print("="*60)
print("DEPTH ANYTHING LORA - INSTALLATION TEST")
print("="*60)
print()

# Test 1: Python version
print("✓ Python version:", sys.version.split()[0])

# Test 2: Import PyTorch
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - CUDA version: {torch.version.cuda}")
        print(f"  - GPU: {torch.cuda.get_device_name(0)}")
        print(f"  - GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
except ImportError as e:
    print(f"✗ PyTorch import failed: {e}")
    sys.exit(1)

# Test 3: Import other dependencies
dependencies = [
    'peft',
    'transformers',
    'cv2',
    'yaml',
    'tqdm',
    'tensorboard',
    'matplotlib',
    'fastapi',
    'numpy'
]

print("\nDependencies:")
for dep in dependencies:
    try:
        if dep == 'cv2':
            import cv2
            print(f"✓ opencv-python: {cv2.__version__}")
        elif dep == 'yaml':
            import yaml
            print(f"✓ PyYAML: {yaml.__version__}")
        else:
            module = __import__(dep)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {dep}: {version}")
    except ImportError:
        print(f"✗ {dep}: NOT INSTALLED")

# Test 4: Check project structure
print("\nProject Structure:")
required_dirs = ['src', 'scripts', 'config', 'api', 'checkpoints']
for dir_name in required_dirs:
    if Path(dir_name).exists():
        print(f"✓ {dir_name}/")
    else:
        print(f"✗ {dir_name}/ - MISSING")

# Test 5: Check Depth-Anything-V2
print("\nDepth-Anything-V2:")
if Path("Depth-Anything-V2").exists():
    print("✓ Depth-Anything-V2 repository found")
else:
    print("✗ Depth-Anything-V2 repository NOT FOUND")
    print("  Run: git clone https://github.com/DepthAnything/Depth-Anything-V2.git")

# Test 6: Check dataset
print("\nDataset:")
dataset_path = Path("../DATASET_DEVOIR")
if dataset_path.exists():
    images_dir = dataset_path / "images"
    depth_dir = dataset_path / "depth"
    
    if images_dir.exists():
        num_images = len(list(images_dir.glob("*.png")))
        print(f"✓ Images directory: {num_images} images found")
    else:
        print("✗ Images directory not found")
    
    if depth_dir.exists():
        num_depth = len(list(depth_dir.glob("*.npy")))
        print(f"✓ Depth directory: {num_depth} depth maps found")
    else:
        print("✗ Depth directory not found")
else:
    print("✗ Dataset directory not found at ../DATASET_DEVOIR")

# Test 7: Check pretrained weights
print("\nPretrained Weights:")
checkpoint_path = Path("checkpoints/depth_anything_v2_vitb.pth")
if checkpoint_path.exists():
    size_mb = checkpoint_path.stat().st_size / (1024**2)
    print(f"✓ Checkpoint found: {size_mb:.1f} MB")
else:
    print("✗ Checkpoint not found at checkpoints/depth_anything_v2_vitb.pth")
    print("  Download from: https://depth-anything-v2.github.io/")

print()
print("="*60)
print("TEST COMPLETE")
print("="*60)
print()

# Summary
if torch.cuda.is_available():
    print("🚀 Ready to train on GPU!")
    print()
    print("Next steps:")
    print("1. Clone Depth-Anything-V2 (if not done)")
    print("2. Download pretrained weights (if not done)")
    print("3. Verify dataset is in ../DATASET_DEVOIR")
    print("4. Run: python scripts/train.py")
else:
    print("⚠️  GPU not available - training will be slow on CPU")
