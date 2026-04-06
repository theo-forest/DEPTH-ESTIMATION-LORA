# Quick Start Guide - Depth Anything LoRA

## ✅ Environment Setup Complete!

Your virtual environment is ready with:
- ✅ PyTorch 2.5.1 with CUDA 12.1
- ✅ GPU Support (NVIDIA GeForce RTX 4060 Laptop GPU)
- ✅ All dependencies installed
- ✅ Configuration optimized for your GPU

## 🚀 Quick Start (3 Steps)

### 1. Activate Environment

**Windows CMD:**
```cmd
activate.bat
```

**PowerShell:**
```powershell
.\activate.ps1
```

**Manual activation:**
```cmd
venv\Scripts\activate
```

### 2. Clone Depth-Anything-V2 (First time only)

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2.git
```

### 3. Download Pretrained Weights (First time only)

1. Visit: https://depth-anything-v2.github.io/
2. Download: `depth_anything_v2_vitb.pth`
3. Place in: `checkpoints/depth_anything_v2_vitb.pth`

## 🎯 Training

### Test Installation
```bash
python test_installation.py
```

### Start Training
```bash
python scripts/train.py
```

### Monitor Training
```bash
tensorboard --logdir logs
```
Then open: http://localhost:6006

### Resume Training
```bash
python scripts/train.py --resume checkpoints/checkpoint_epoch_10.pth
```

## 📊 Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth
```

Results saved to: `outputs/evaluation/`

## 🔮 Inference

### Single Image
```bash
python scripts/inference.py --checkpoint checkpoints/best_model.pth --input path/to/image.png --save-vis
```

### Batch Processing
```bash
python scripts/inference.py --checkpoint checkpoints/best_model.pth --input path/to/images/
```

## ⚙️ Configuration

Your GPU configuration (RTX 4060 Laptop - 8GB VRAM):
- Batch size: 2 (optimized for 8GB VRAM)
- Mixed precision: Enabled (saves memory)
- Num workers: 0 (Windows compatibility)

To adjust, edit: `config/training_config.yaml`

## 📁 Dataset Structure

Ensure your dataset is organized:
```
DATASET_DEVOIR/
├── images/
│   ├── image_001.png
│   └── ...
└── depth/
    ├── image_001.npy
    └── ...
```

## 🐛 Troubleshooting

### Out of Memory Error
Reduce batch size in `config/training_config.yaml`:
```yaml
training:
  batch_size: 1  # or even 1 if needed
```

### Module Not Found
Make sure virtual environment is activated:
```cmd
venv\Scripts\activate
```

### CUDA Error
Check GPU availability:
```bash
python check_gpu.py
```

## 📝 For Your Report

After training, you'll have:
- `logs/` - TensorBoard logs with training curves
- `outputs/evaluation/evaluation_results.json` - All metrics
- `outputs/evaluation/comparison_grid.png` - Visual comparisons
- `checkpoints/best_model.pth` - Best model weights

## 🎓 Tips

1. **Start small**: Test with 1-2 epochs first
2. **Monitor GPU**: Use Task Manager → Performance → GPU
3. **Save often**: Checkpoints saved every 5 epochs
4. **Use TensorBoard**: Monitor training in real-time

## 📞 Need Help?

Run the test script to diagnose issues:
```bash
python test_installation.py
```

---

**You're all set! Happy training! 🚀**
