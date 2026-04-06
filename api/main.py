"""
FastAPI application for depth estimation
"""

import io
import sys
import torch
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pathlib import Path
from PIL import Image
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_model
from src.data import create_val_transform
from src.utils import colorize_depth


# Initialize FastAPI app
app = FastAPI(
    title="Depth Anything V2 LoRA API",
    description="API for monocular depth estimation using fine-tuned Depth Anything V2 with LoRA",
    version="1.0.0"
)

# Global variables for model
model = None
transform = None
config = None
device = None


def load_model_and_config():
    """Load model and configuration on startup"""
    global model, transform, config, device
    
    # Load config
    config_path = "config/training_config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = create_model(config, device=str(device))
    
    # Load checkpoint
    checkpoint_path = "checkpoints/best_model.pth"
    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print("⚠️  Warning: No checkpoint found, using untrained model")
    
    model.eval()
    
    # Create transform
    transform = create_val_transform(config)
    
    print("✅ Model loaded successfully")


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model_and_config()


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Depth Anything V2 LoRA API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Upload image for depth prediction",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }


@app.post("/predict")
async def predict_depth(
    file: UploadFile = File(...),
    return_colored: bool = True,
    return_array: bool = False
):
    """
    Predict depth map from uploaded image.
    
    Args:
        file: Uploaded image file
        return_colored: Whether to return colorized depth map
        return_array: Whether to return raw depth values as JSON
        
    Returns:
        Depth prediction (colored image or JSON array)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        dummy_depth = np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.float32)
        img_transformed, _ = transform(img_rgb, dummy_depth)
        img_tensor = torch.from_numpy(img_transformed).permute(2, 0, 1).float()
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            pred_depth = model(img_tensor)
            pred_depth = pred_depth[0, 0].cpu().numpy()
        
        # Return results
        if return_array:
            # Return as JSON array
            return JSONResponse(content={
                "depth_map": pred_depth.tolist(),
                "shape": pred_depth.shape,
                "min_depth": float(pred_depth.min()),
                "max_depth": float(pred_depth.max()),
                "mean_depth": float(pred_depth.mean())
            })
        
        if return_colored:
            # Return colorized depth map as image
            depth_colored = colorize_depth(pred_depth)
            depth_colored_bgr = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)
            
            # Encode as PNG
            success, buffer = cv2.imencode('.png', depth_colored_bgr)
            if not success:
                raise HTTPException(status_code=500, detail="Failed to encode image")
            
            return StreamingResponse(
                io.BytesIO(buffer.tobytes()),
                media_type="image/png",
                headers={"Content-Disposition": "inline; filename=depth_map.png"}
            )
        
        # Return raw depth map as grayscale image
        depth_normalized = ((pred_depth - pred_depth.min()) / 
                          (pred_depth.max() - pred_depth.min()) * 255).astype(np.uint8)
        success, buffer = cv2.imencode('.png', depth_normalized)
        
        if not success:
            raise HTTPException(status_code=500, detail="Failed to encode image")
        
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type="image/png",
            headers={"Content-Disposition": "inline; filename=depth_map.png"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/metrics")
async def get_metrics():
    """Get model performance metrics (if available)"""
    metrics_path = Path("outputs/evaluation/evaluation_results.json")
    
    if not metrics_path.exists():
        return {
            "message": "No evaluation metrics available",
            "note": "Run evaluation script to generate metrics"
        }
    
    import json
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    return metrics


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
