@echo off
REM 启动Gradio前端界面

echo ==========================================
echo 启动DEGSTalk Gradio界面
echo ==========================================

REM 激活conda环境
call conda activate degs 2>nul
if %errorlevel% neq 0 (
    call conda activate degstalk 2>nul
    if %errorlevel% neq 0 (
        echo 警告: 未找到conda环境，使用系统Python
    )
)

REM 切换到脚本目录
cd /d "%~dp0"

REM 安装Gradio依赖
if exist "frontend\requirements_gradio.txt" (
    echo 安装Gradio依赖...
    echo 注意: 如果遇到版本冲突，可能需要先卸载旧版本
    pip uninstall -y gradio huggingface_hub 2>nul
    pip install -r frontend\requirements_gradio.txt
)

REM 设置环境变量
set PYTHONPATH=%PYTHONPATH%;%CD%
set API_BASE_URL=http://localhost:5000/api

REM 启动Gradio
echo.
echo Gradio界面将启动在: http://localhost:7860
echo 确保API服务器已启动在: http://localhost:5000
echo.
echo 按 Ctrl+C 停止服务
echo ==========================================
echo.

python frontend\gradio_app.py

pause
