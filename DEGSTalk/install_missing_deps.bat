@echo off
REM Install missing dependencies for DEGSTalk
REM This script installs commonly missing packages

echo ========================================
echo Installing Missing Dependencies
echo ========================================
echo.

REM Activate conda environment
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    echo WARNING: Failed to activate conda environment 'degs'
    echo Please activate it manually: conda activate degs
    echo.
    set /p continue="Continue anyway? (y/n): "
    if /i not "%continue%"=="y" exit /b 1
)

echo Installing face_alignment...
pip install face-alignment

echo.
echo Installing other common dependencies...
pip install python-speech-features
pip install resampy
pip install soundfile
pip install imageio-ffmpeg
pip install lpips
pip install plyfile
pip install timm==0.9.16
pip install mediapipe
pip install prettytable
pip install protobuf==3.20.2
pip install librosa==0.10.1

echo.
echo Installing all requirements from requirements.txt...
pip install --no-build-isolation -r requirements.txt

echo.
echo ========================================
echo Installation complete!
echo ========================================
pause
