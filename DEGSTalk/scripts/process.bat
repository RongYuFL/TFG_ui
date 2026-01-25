@echo off
REM Windows version of process.sh
REM Processes a video dataset

REM Activate conda environment
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    echo WARNING: Failed to activate conda environment 'degs'
    echo Please activate it manually: conda activate degs
)

if "%~1"=="" (
    echo Usage: process.bat ^<dataset_path^> [gpu_id]
    echo Example: process.bat data\Obama 0
    exit /b 1
)

set dataset=%~1
set gpu_id=%~2

if "%gpu_id%"=="" set gpu_id=0

REM Set CUDA device
set CUDA_VISIBLE_DEVICES=%gpu_id%

REM Extract dataset name from path
for %%F in ("%dataset%") do set dataset_name=%%~nF

REM Check if video file exists
set video_file=%dataset%\%dataset_name%.mp4
if not exist "%video_file%" (
    echo.
    echo ERROR: Video file not found: %video_file%
    echo.
    echo Please make sure:
    echo 1. The directory exists: %dataset%
    echo 2. The video file is named: %dataset_name%.mp4
    echo 3. The video file is placed in: %dataset%\
    echo.
    echo Example:
    echo   - Create directory: mkdir data\Obama
    echo   - Place video file: data\Obama\Obama.mp4
    echo.
    pause
    exit /b 1
)

echo Processing dataset: %dataset%
echo Dataset name: %dataset_name%
echo Video file: %video_file%
echo GPU ID: %gpu_id%
echo.

python data_utils\process.py "%video_file%"

pause
