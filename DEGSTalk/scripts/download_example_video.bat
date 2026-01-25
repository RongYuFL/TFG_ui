@echo off
REM Download example video for testing
REM Downloads Obama video from AD-NeRF dataset

echo ========================================
echo Downloading Example Video (Obama)
echo ========================================
echo.

REM Create directory if it doesn't exist
if not exist "data\Obama" mkdir "data\Obama"

REM Check if file already exists
if exist "data\Obama\Obama.mp4" (
    echo Video file already exists: data\Obama\Obama.mp4
    set /p overwrite="Do you want to download again? (y/n): "
    if /i not "%overwrite%"=="y" (
        echo Skipping download.
        pause
        exit /b 0
    )
)

echo Downloading Obama.mp4...
echo This may take a few minutes depending on your internet connection...
echo.

powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/dataset/vids/Obama.mp4?raw=true' -OutFile 'data\Obama\Obama.mp4'"

if exist "data\Obama\Obama.mp4" (
    echo.
    echo ========================================
    echo Download complete!
    echo Video saved to: data\Obama\Obama.mp4
    echo ========================================
    echo.
    echo You can now run:
    echo   scripts\process.bat data\Obama 0
    echo.
) else (
    echo.
    echo ERROR: Download failed!
    echo Please try downloading manually from:
    echo https://github.com/YudongGuo/AD-NeRF/blob/master/dataset/vids/Obama.mp4
    echo.
)

pause
