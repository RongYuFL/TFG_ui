#!/bin/bash
# 启动Gradio前端界面

echo "=========================================="
echo "启动DEGSTalk Gradio界面"
echo "=========================================="

# 激活conda环境
if command -v conda &> /dev/null; then
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate degs 2>/dev/null || conda activate degstalk 2>/dev/null || echo "警告: 未找到conda环境"
fi

# 切换到脚本目录
cd "$(dirname "$0")"

# 安装Gradio依赖
if [ -f "frontend/requirements_gradio.txt" ]; then
    echo "安装Gradio依赖..."
    echo "注意: 如果遇到版本冲突，可能需要先卸载旧版本"
    pip uninstall -y gradio huggingface_hub 2>/dev/null || true
    pip install -r frontend/requirements_gradio.txt
fi

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export API_BASE_URL="http://localhost:5000/api"

# 启动Gradio
echo ""
echo "Gradio界面将启动在: http://localhost:7860"
echo "确保API服务器已启动在: http://localhost:5000"
echo ""
echo "按 Ctrl+C 停止服务"
echo "=========================================="
echo ""

python frontend/gradio_app.py
