@echo off
REM Complete installation and setup script for DEGSTalk using 'degs' conda environment
REM This script will guide you through the installation process

echo ========================================
echo DEGSTalk Installation and Setup
echo Using conda environment: degs
echo ========================================
echo.

REM Check if conda is available
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Conda not found in PATH.
    echo Please install Anaconda or Miniconda first.
    pause
    exit /b 1
)

REM Activate degs environment
echo Activating conda environment 'degs'...
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    echo.
    echo WARNING: Conda environment 'degs' not found.
    echo.
    set /p create_env="Do you want to create it now? (y/n): "
    if /i "%create_env%"=="y" (
        echo Creating conda environment 'degs' with Python 3.9.19...
        conda create -n degs python=3.9.19 -y
        if %errorlevel% neq 0 (
            echo ERROR: Failed to create conda environment.
            pause
            exit /b 1
        )
        echo Activating newly created environment...
        call conda activate degs
    ) else (
        echo Please create the environment manually: conda create -n degs python=3.9.19
        pause
        exit /b 1
    )
) else (
    echo Successfully activated conda environment 'degs'
)

echo.
echo ========================================
echo Step 1: Installing PyTorch with CUDA 11.8
echo ========================================
echo.
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
if %errorlevel% neq 0 (
    echo ERROR: Failed to install PyTorch
    pause
    exit /b 1
)

echo.
echo ========================================
echo Step 2: Installing requirements.txt
echo ========================================
echo.
pip install --no-build-isolation -r requirements.txt
if %errorlevel% neq 0 (
    echo WARNING: Some packages from requirements.txt may have failed to install
    echo You may need to install them manually later
)

echo.
echo ========================================
echo Step 3: Installing PyTorch3D
echo ========================================
echo.
echo Installing PyTorch3D (this may take a while)...
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
if %errorlevel% neq 0 (
    echo WARNING: PyTorch3D installation failed, trying alternative method...
    python scripts\install_pytorch3d.py
)

echo.
echo ========================================
echo Step 4: Installing TensorFlow GPU
echo ========================================
echo.
pip install tensorflow-gpu==2.8.1

echo.
echo ========================================
echo Installation Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Install CUDA extensions (if needed):
echo    - cd submodules\diff-gaussian-rasterization ^&^& pip install .
echo    - cd submodules\simple-knn ^&^& pip install .
echo    - cd gridencoder ^&^& pip install .
echo.
echo 2. Prepare data files:
echo    - Run: scripts\prepare.bat
echo    - Download 3DMM model from https://faces.dmi.unibas.ch/bfm/main.php?nav=1-1-0^&id=details
echo    - Copy 01_MorphableModel.mat to data_utils\face_tracking\3DMM\
echo    - Run: python data_utils\face_tracking\convert_BFM.py
echo.
echo 3. Prepare EasyPortrait:
echo    - pip install -U openmim
echo    - mim install mmcv-full==1.7.1
echo    - Download model weight to data_utils\easyportrait\
echo.
echo 4. Install SMIRK (optional):
echo    - pip install -U gdown
echo    - scripts\smirk_quick_install.bat
echo.
pause
