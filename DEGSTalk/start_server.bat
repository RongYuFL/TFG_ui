@echo off
REM Windows启动脚本

echo ==========================================
echo DEGSTalk 服务启动脚本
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

REM 检查依赖
if not exist "api" (
    echo 错误: 未找到api目录
    pause
    exit /b 1
)

REM 安装API依赖
if exist "api\requirements_api.txt" (
    echo 安装API依赖...
    pip install -q -r api\requirements_api.txt
)

REM 设置环境变量
set FLASK_APP=api\app.py
set FLASK_ENV=development
set PYTHONPATH=%PYTHONPATH%;%CD%

REM 加载环境变量（如果存在.env文件）
if exist ".env" (
    echo 加载环境变量...
    for /f "tokens=*" %%a in (.env) do set %%a
)

REM 启动API服务器
echo.
echo ==========================================
echo 启动API服务器...
echo ==========================================
echo API地址: http://localhost:5000
echo 前端地址: 打开 frontend\index.html
echo.
echo 提示: 
echo   1. 保持此窗口运行
echo   2. 用浏览器打开 frontend\index.html
echo   3. 如果API不在localhost:5000，请在设置中修改
echo.
echo 按 Ctrl+C 停止服务
echo ==========================================
echo.

python api\app.py

pause
