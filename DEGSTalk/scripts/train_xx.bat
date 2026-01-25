@echo off
REM Windows version of train_xx.sh
REM Trains the model on a dataset

REM Activate conda environment
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    echo WARNING: Failed to activate conda environment 'degs'
    echo Please activate it manually: conda activate degs
)

if "%~1"=="" (
    echo Usage: train_xx.bat ^<dataset_path^> ^<workspace_path^> [gpu_id] [other_args]
    echo Example: train_xx.bat data\Obama output\Obama 0
    exit /b 1
)

set dataset=%~1
set workspace=%~2
set gpu_id=%~3
set other_args=%~4

if "%gpu_id%"=="" set gpu_id=0

REM Set CUDA device
set CUDA_VISIBLE_DEVICES=%gpu_id%

echo Dataset: %dataset%
echo Workspace: %workspace%
echo GPU ID: %gpu_id%

REM Train mouth model
if not exist "%workspace%\chkpnt_mouth_latest.pth" (
    echo Training mouth model...
    python train_mouth.py -s %dataset% -m %workspace% %other_args%
) else (
    echo %workspace%\chkpnt_mouth_latest.pth exists
)

REM Train face model
if not exist "%workspace%\chkpnt_face_latest.pth" (
    echo Training face model...
    python train_face_w_hair.py -s %dataset% -m %workspace% --init_num 2000 --densify_grad_threshold 0.0005 %other_args%
) else (
    echo %workspace%\chkpnt_face_latest.pth exists
)

REM Train fuse model
if not exist "%workspace%\chkpnt_fuse_latest.pth" (
    echo Training fuse model...
    python train_fuse_w_hair.py -s %dataset% -m %workspace% --opacity_lr 0.001 %other_args%
) else (
    echo %workspace%\chkpnt_fuse_latest.pth exists
)

REM Synthesize and evaluate
echo Synthesizing...
python synthesize_fuse.py -s %dataset% -m %workspace% --eval %other_args%

echo Calculating metrics...
python metrics.py %workspace%\test\ours_None\renders\out.mp4 %workspace%\test\ours_None\gt\out.mp4

pause
