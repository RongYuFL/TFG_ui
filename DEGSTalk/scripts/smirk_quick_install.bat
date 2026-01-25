@echo off
REM Windows version of smirk_quick_install.sh
REM Downloads FLAME model and SMIRK pretrained model

REM Activate conda environment
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    echo WARNING: Failed to activate conda environment 'degs'
    echo Please activate it manually: conda activate degs
)

echo ========================================
echo SMIRK Quick Install for Windows
echo ========================================
echo.
echo If you do not have an account you can register at https://flame.is.tue.mpg.de/
echo.

set /p username="Username (FLAME): "
set /p password="Password (FLAME): "

REM URL encode function (simplified version)
REM Note: This is a basic implementation. For full URL encoding, PowerShell would be better.

echo.
echo Downloading FLAME2020...
powershell -Command "$username = '%username%'; $password = '%password%'; $username = [System.Web.HttpUtility]::UrlEncode($username); $password = [System.Web.HttpUtility]::UrlEncode($password); $url = 'https://download.is.tue.mpg.de/download.php?domain=flame&sfile=FLAME2020.zip&resume=1'; $body = 'username=' + $username + '&password=' + $password; Invoke-WebRequest -Uri $url -Method POST -Body $body -OutFile 'FLAME2020.zip' -SkipCertificateCheck"

if exist "FLAME2020.zip" (
    echo Extracting FLAME2020.zip...
    if not exist "assets\FLAME2020" mkdir "assets\FLAME2020"
    powershell -Command "Expand-Archive -Path 'FLAME2020.zip' -DestinationPath 'assets\FLAME2020' -Force"
    del FLAME2020.zip
    echo FLAME2020 extracted successfully.
) else (
    echo ERROR: Failed to download FLAME2020.zip
    pause
    exit /b 1
)

echo.
echo Downloading Mediapipe Face Mesh model...
if not exist "assets" mkdir "assets"
powershell -Command "Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task' -OutFile 'assets\face_landmarker.task'"

echo.
echo Downloading pretrained SMIRK model...
if not exist "data_utils\smirk\pretrained_models" mkdir "data_utils\smirk\pretrained_models"
powershell -Command "Invoke-WebRequest -Uri 'https://drive.google.com/uc?export=download&id=1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE' -OutFile 'data_utils\smirk\pretrained_models\smirk_model.pth'"

echo.
echo ========================================
echo Optional: Download files for SMIRK training
echo ========================================
set /p download_training="Do you want to download training files? (y/n): "

if /i "%download_training%"=="y" (
    echo.
    echo Downloading expression templates...
    powershell -Command "Invoke-WebRequest -Uri 'https://drive.google.com/uc?export=download&id=1wEL7KPHw2kl5DxP0UAB3h9QcQLXk7BM_' -OutFile 'expression_templates_famos.zip'"
    if exist "expression_templates_famos.zip" (
        powershell -Command "Expand-Archive -Path 'expression_templates_famos.zip' -DestinationPath 'assets' -Force"
        del expression_templates_famos.zip
    )
    
    echo.
    echo To download EMOCA for expression loss, please register at: https://emoca.is.tue.mpg.de/
    set /p agreed="Have you registered and agreed to the license terms? (y/n): "
    
    if /i "%agreed%"=="y" (
        echo Downloading EMOCA ResNet50...
        powershell -Command "Invoke-WebRequest -Uri 'https://download.is.tue.mpg.de/emoca/assets/EmotionRecognition/image_based_networks/ResNet50.zip' -OutFile 'ResNet50.zip'"
        if exist "ResNet50.zip" (
            powershell -Command "Expand-Archive -Path 'ResNet50.zip' -DestinationPath 'assets' -Force"
            del ResNet50.zip
        )
        
        echo Downloading MICA...
        powershell -Command "Invoke-WebRequest -Uri 'https://keeper.mpdl.mpg.de/f/db172dc4bd4f4c0f96de/?dl=1' -OutFile 'assets\mica.tar'"
    )
)

echo.
echo ========================================
echo Finished downloading all files.
echo ========================================
pause
