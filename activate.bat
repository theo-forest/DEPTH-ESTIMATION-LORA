@echo off
REM Activation script for Windows

echo ========================================
echo Depth Anything LoRA - Environment Setup
echo ========================================
echo.

REM Activate virtual environment
call venv\Scripts\activate.bat

echo.
echo ✅ Virtual environment activated!
echo.
echo GPU Information:
python check_gpu.py
echo.
echo ========================================
echo Ready to train! Use these commands:
echo.
echo   Training:   python scripts\train.py
echo   Evaluate:   python scripts\evaluate.py --checkpoint checkpoints\best_model.pth
echo   Inference:  python scripts\inference.py --checkpoint checkpoints\best_model.pth --input path\to\image.png
echo.
echo ========================================
