@echo off
REM 修复Gradio依赖问题

echo ==========================================
echo 修复Gradio依赖
echo ==========================================

call conda activate degs 2>nul
if %errorlevel% neq 0 (
    call conda activate degstalk 2>nul
)

echo.
echo 步骤1: 卸载可能有冲突的包...
pip uninstall -y gradio huggingface_hub gradio_client

echo.
echo 步骤2: 安装兼容版本的Gradio...
pip install gradio==3.50.2

echo.
echo 步骤3: 安装兼容版本的huggingface_hub...
pip install "huggingface_hub<0.20.0"

echo.
echo 步骤4: 安装其他依赖...
pip install requests>=2.28.0

echo.
echo ==========================================
echo 修复完成！
echo 现在可以运行 start_gradio.bat
echo ==========================================
pause
