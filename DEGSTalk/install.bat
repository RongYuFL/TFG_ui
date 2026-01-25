@echo off
REM Windows installation script for DEGSTalk
REM This script installs the required Python packages

echo ========================================
echo DEGSTalk Windows Installation
echo ========================================
echo.

REM Check if conda is available
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo WARNING: Conda not found in PATH. Please activate your conda environment manually.
    echo Example: conda activate degs
    echo.
    set /p continue="Continue anyway? (y/n): "
    if /i not "%continue%"=="y" exit /b 1
) else (
    echo Activating conda environment 'degs'...
    REM Try to activate degs environment, if it doesn't exist, user needs to create it first
    call conda activate degs 2>nul
    if %errorlevel% neq 0 (
        echo WARNING: Conda environment 'degs' not found.
        echo Please create it first: conda create -n degs python=3.9.19
        echo.
        set /p continue="Continue anyway? (y/n): "
        if /i not "%continue%"=="y" exit /b 1
    ) else (
        echo Successfully activated conda environment 'degs'
    )
)

echo.
echo Installing PyTorch with CUDA 11.8...
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

echo.
echo Installing requirements.txt...
echo Note: Some packages may need to be installed separately if they fail here.
pip install --no-build-isolation -r requirements.txt

echo.
echo Installing commonly missing dependencies...
pip install face-alignment python-speech-features resampy soundfile imageio-ffmpeg lpips plyfile
pip install timm==0.9.16 mediapipe prettytable protobuf==3.20.2 librosa==0.10.1

echo.
echo Installing PyTorch3D...
pip install "git+https://github.com/facebookresearch/pytorch3d.git"

echo.
echo Installing TensorFlow GPU...
pip install tensorflow-gpu==2.8.1

echo.
echo ========================================
echo Installation complete!
echo ========================================
echo.
echo Next steps:
echo 1. Run: scripts\prepare.bat
echo 2. Download 3DMM model from https://faces.dmi.unibas.ch/bfm/main.php?nav=1-1-0^&id=details
echo 3. Copy 01_MorphableModel.mat to data_utils\face_tracking\3DMM\
echo 4. Run: python data_utils\face_tracking\convert_BFM.py
echo.
pause
