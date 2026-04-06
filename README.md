# Depth Anything V2 - LoRA Fine-Tuning Project

Professional implementation of LoRA (Low-Rank Adaptation) fine-tuning for the Depth Anything V2 monocular depth estimation model.

## 📋 Project Overview

This project fine-tunes the Depth Anything V2 model using LoRA on a custom RGB-D dataset. The goal is to adapt the model to predict depth maps that closely match ground truth depth from point cloud data.

**Key Features:**
- ✅ Complete LoRA integration with Depth Anything V2
- ✅ Professional training pipeline with metrics tracking
- ✅ TensorBoard logging and visualization
- ✅ Comprehensive evaluation metrics
- ✅ FastAPI deployment
- ✅ Docker containerization
- ✅ Ready for GPU cluster deployment

## 🏗️ Project Structure

```
depth-anything-lora/
├── config/
│   └── training_config.yaml       # Training configuration
├── src/
│   ├── data/                      # Dataset and transforms
│   ├── models/                    # Model and losses
│   ├── training/                  # Trainer and metrics
│   └── utils/                     # Utilities
├── scripts/
│   ├── train.py                   # Training script
│   ├── evaluate.py                # Evaluation script
│   └── inference.py               # Inference script
├── api/
│   └── main.py                    # FastAPI application
├── checkpoints/                   # Model checkpoints
├── logs/                          # Training logs
├── outputs/                       # Predictions and visualizations
├── Dockerfile                     # Docker configuration
├── docker-compose.yml             # Docker Compose
├── requirements.txt               # Python dependencies
└── environment.yml                # Conda environment
```

## 🚀 Quick Start

### 1. Environment Setup

**Option A: Using Conda (Recommended for cluster)**
```bash
conda env create -f environment.yml
conda activate depth-lora
```

**Option B: Using pip**
```bash
pip install -r requirements.txt
```

### 2. Clone Depth-Anything-V2 Repository

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2.git
```

### 3. Download Pretrained Weights

Download the Depth Anything V2 checkpoint from [https://depth-anything-v2.github.io/](https://depth-anything-v2.github.io/)

Place the checkpoint in `checkpoints/depth_anything_v2_vitb.pth`

### 4. Prepare Dataset

Organize your dataset as follows:
```
DATASET_DEVOIR/
├── images/
│   ├── image_001.png
│   ├── image_002.png
│   └── ...
└── depth/
    ├── image_001.npy
    ├── image_002.npy
    └── ...
```

The depth files should be numpy arrays containing either:
- 2D depth maps (H, W)
- 3D point clouds (H, W, 3) - Z channel will be extracted

## 🎯 Training

### Basic Training

```bash
cd depth-anything-lora
python scripts/train.py --config config/training_config.yaml
```

### Training with Custom Parameters

```bash
python scripts/train.py \
    --config config/training_config.yaml \
    --epochs 50 \
    --batch-size 4 \
    --lr 1e-4 \
    --device cuda
```

### Resume Training

```bash
python scripts/train.py \
    --config config/training_config.yaml \
    --resume checkpoints/checkpoint_epoch_10.pth
```

### Monitor Training

```bash
tensorboard --logdir logs
```

Open http://localhost:6006 in your browser

## 📊 Evaluation

### Evaluate Trained Model

```bash
python scripts/evaluate.py \
    --config config/training_config.yaml \
    --checkpoint checkpoints/best_model.pth \
    --output-dir outputs/evaluation
```

This will generate:
- `evaluation_results.json` - Metrics in JSON format
- `comparison_grid.png` - Visual comparison of predictions

### Metrics Computed

- **Absolute Relative Error (AbsRel)**: Lower is better
- **Root Mean Square Error (RMSE)**: Lower is better
- **RMSE (log)**: Lower is better
- **Threshold Accuracies (δ < 1.25, 1.25², 1.25³)**: Higher is better

## 🔮 Inference

### Single Image

```bash
python scripts/inference.py \
    --config config/training_config.yaml \
    --checkpoint checkpoints/best_model.pth \
    --input path/to/image.png \
    --output-dir outputs/inference \
    --save-vis
```

### Batch Inference

```bash
python scripts/inference.py \
    --config config/training_config.yaml \
    --checkpoint checkpoints/best_model.pth \
    --input path/to/images/ \
    --output-dir outputs/inference
```

## 🌐 API Deployment

### Run Locally

```bash
cd depth-anything-lora
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### API Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `POST /predict` - Upload image for depth prediction
- `GET /metrics` - Model performance metrics
- `GET /docs` - Interactive API documentation

### Example API Usage

```python
import requests

# Upload image
with open('test_image.png', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/predict', files=files)

# Save depth map
with open('depth_map.png', 'wb') as f:
    f.write(response.content)
```

### Using cURL

```bash
curl -X POST "http://localhost:8000/predict" \
    -F "file=@test_image.png" \
    --output depth_map.png
```

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t depth-lora:latest .
```

### Run with Docker Compose

```bash
docker-compose up -d
```

The API will be available at http://localhost:8000

### Stop Container

```bash
docker-compose down
```

## ⚙️ Configuration

Edit `config/training_config.yaml` to customize:

- **Data paths**: Dataset location
- **Model architecture**: Encoder type, features
- **LoRA parameters**: Rank, alpha, dropout
- **Training**: Batch size, learning rate, epochs
- **Loss function**: BerHu, L1, MSE, or combined
- **Augmentation**: Flip, brightness, contrast
- **Logging**: TensorBoard, save frequency

## 📈 Results Visualization

The project automatically generates:

1. **Training Curves** (TensorBoard)
   - Loss curves (train/val)
   - Metrics over epochs
   - Learning rate schedule

2. **Depth Map Visualizations**
   - RGB input
   - Predicted depth (colorized)
   - Ground truth depth (colorized)

3. **Comparison Grids**
   - Side-by-side comparisons
   - Multiple samples

## 🎓 For Academic Report

The project logs all necessary metrics for your report:

1. **Training Metrics**
   - Located in `logs/` (TensorBoard format)
   - Can be exported to CSV/JSON

2. **Evaluation Results**
   - `outputs/evaluation/evaluation_results.json`
   - Contains all standard depth metrics

3. **Visualizations**
   - `outputs/evaluation/comparison_grid.png`
   - Can generate more with evaluation script

4. **Model Information**
   - LoRA parameters: ~450K trainable (0.46% of total)
   - Base model: Depth Anything V2 (ViT-B)
   - Training time and GPU usage logged

## 🔧 Troubleshooting

### CUDA Out of Memory
- Reduce batch size in config
- Use gradient accumulation
- Enable mixed precision training

### DataLoader Errors (Windows)
- Set `num_workers: 0` in config
- This is already configured for Windows compatibility

### Missing Depth-Anything-V2
```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2.git
```

## 📝 Citation

If you use this code, please cite:

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}
```

## 📄 License

This project is for academic purposes. Please refer to the Depth Anything V2 license for the base model.

## 🤝 Contributing

For issues or improvements, please create an issue or pull request.

## 📧 Contact

For questions about this implementation, please refer to the course materials or contact your instructor.

---

**Good luck with your M2 project! 🎓**
