#!/bin/bash
# 启动DEGSTalk完整服务

echo "=========================================="
echo "DEGSTalk 服务启动脚本"
echo "=========================================="

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "错误: 未找到Python，请先安装Python 3.9"
    exit 1
fi

# 激活conda环境（如果使用conda）
if command -v conda &> /dev/null; then
    echo "激活conda环境..."
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate degs 2>/dev/null || conda activate degstalk 2>/dev/null || echo "警告: 未找到conda环境"
fi

# 检查依赖
echo "检查依赖..."
cd "$(dirname "$0")"

if [ ! -d "api" ]; then
    echo "错误: 未找到api目录"
    exit 1
fi

# 安装API依赖
if [ -f "api/requirements_api.txt" ]; then
    echo "安装API依赖..."
    pip install -q -r api/requirements_api.txt
fi

# 设置环境变量
export FLASK_APP=api/app.py
export FLASK_ENV=development
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 华为云配置（从环境变量或配置文件读取）
if [ -f ".env" ]; then
    echo "加载环境变量..."
    export $(cat .env | grep -v '^#' | xargs)
fi

# 启动API服务器
echo "=========================================="
echo "启动API服务器..."
echo "=========================================="
echo "API地址: http://localhost:5000"
echo "前端地址: 打开 frontend/index.html"
echo ""
echo "提示:"
echo "  1. 保持此终端运行"
echo "  2. 用浏览器打开 frontend/index.html"
echo "  3. 如果API不在localhost:5000，请在设置中修改"
echo ""
echo "按 Ctrl+C 停止服务"
echo "=========================================="
echo ""

python api/app.py
