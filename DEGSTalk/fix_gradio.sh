#!/bin/bash
# 修复Gradio依赖问题

echo "=========================================="
echo "修复Gradio依赖"
echo "=========================================="

# 激活conda环境
if command -v conda &> /dev/null; then
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate degs 2>/dev/null || conda activate degstalk 2>/dev/null
fi

echo ""
echo "步骤1: 卸载可能有冲突的包..."
pip uninstall -y gradio huggingface_hub gradio_client 2>/dev/null || true

echo ""
echo "步骤2: 安装兼容版本的Gradio..."
pip install gradio==3.50.2

echo ""
echo "步骤3: 安装兼容版本的huggingface_hub..."
pip install "huggingface_hub<0.20.0"

echo ""
echo "步骤4: 安装其他依赖..."
pip install requests>=2.28.0

echo ""
echo "=========================================="
echo "修复完成！"
echo "现在可以运行 ./start_gradio.sh"
echo "=========================================="
