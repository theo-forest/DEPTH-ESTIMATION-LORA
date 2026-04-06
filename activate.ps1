# PowerShell activation script

Write-Host "========================================"
Write-Host "Depth Anything LoRA - Environment Setup"
Write-Host "========================================"
Write-Host ""

# Activate virtual environment
& .\venv\Scripts\Activate.ps1

Write-Host ""
Write-Host "✅ Virtual environment activated!"
Write-Host ""
Write-Host "GPU Information:"
python check_gpu.py
Write-Host ""
Write-Host "========================================"
Write-Host "Ready to train! Use these commands:"
Write-Host ""
Write-Host "  Training:   python scripts\train.py"
Write-Host "  Evaluate:   python scripts\evaluate.py --checkpoint checkpoints\best_model.pth"
Write-Host "  Inference:  python scripts\inference.py --checkpoint checkpoints\best_model.pth --input path\to\image.png"
Write-Host ""
Write-Host "========================================"
