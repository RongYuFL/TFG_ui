**⚠️ 提交特别说明**：
由于先前文件改动较多，且我们各自创建了可在 Linux 和适配 Windows 运行的两个版本，项目总体积巨大（含模型、数据集、Docker 镜像等），受 GitHub 单次提交 2GB 及单文件 100MB 限制无法完整上传。
因此，本仓库仅挑选核心 `.py` 源代码文件上传。
**完整项目文件请参照以下百度网盘链接：**
**链接**：https://pan.baidu.com/s/18V_jRC-sTDh1AzV2kMfYNw?pwd=kmxm 
**提取码**：kmxm
# 基于 MimicTalk 的数字人视频生成系统

这是一款基于 **MimicTalk** 的数字人视频生成系统，具备模型训练、视频制作与实时对话功能。系统的核心特点包括：

## 核心功能

### 模型训练

- 支持 **MimicTalk** 模型
- 提供跳过数据预处理功能，允许直接使用已有数据
- 实时推送训练进度

### 视频生成

- 用户可上传音频或通过 TTS 语音生成音频
- 支持本地或云端渲染
- 实时推送视频生成进度

### 实时对话

- 提供语音识别（Whisper）
- 使用 **通义千问 AI** 进行 AI 对话
- 生成数字人视频并实时推送进度

这个系统为用户提供了一个完整的数字人对话和视频生成体验，涵盖了从语音输入到视频输出的全过程。

## 快速开始

我们的系统有 **Windows** 与 **Linux** 两个版本，已在 **torch 2.4.0+cu121** 和 **torch 2.5.1+cu124** 两个版本的 **PyTorch** 上进行测试。

### 环境要求

| 组件   | 最低要求                     | 推荐配置                     |
|--------|------------------------------|------------------------------|
| Python | 3.9                          | 3.9                          |
| GPU    | NVIDIA GPU (>=8GB)            | NVIDIA RTX 4090 (24GB)       |
| 内存   | 16GB                         | 32GB+                        |
| 操作系统 | Linux/Windows/macOS*       | Ubuntu 20.04 / Windows 11    |

> 注意：我们的代码分为 Linux 与 Windows 两个版本。我们重构了 MimicTalk 的代码以实现原生支持 Windows，同时我们也提供了 Docker 以便在 Windows 上方便地运行 Linux 版本。

### 安装步骤

1. **克隆项目并安装依赖**

   在命令行执行以下命令：

   ```bash
   cd <MimicTalk>
   conda create -n mimictalk python=3.9
   conda activate mimictalk
   pip install -r docs/prepare_env/requirements.txt -v
   pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
   pip install cython
   pip install openmim==0.3.9
   mim install mmcv==2.1.0
   pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

2. **安装后端依赖**

   ```bash
   pip install flask paramiko scp  # 可选：语音识别、TTS 等依赖
   pip install openai-whisper TTS pyttsx3 zhipuai speech_recognition
   
3. **启动服务**
   ```bash
   python app.py
   然后打开浏览器访问：http://127.0.0.1:5001
   
### Docker 调用说明
项目目录结构如下：

```
   /vedio_talk/MimicTalk/
   │
   ├── docker_build/ <-- 我们在这里工作
   │ ├── Dockerfile
   │ ├── requirements.txt
   │ └── pytorch3d-0.7.9/ <-- 将此文件夹放这里，方便 COPY
   │
   └── ... (项目其他源码)
```

### Docker 调用说明
1. **加载本地基础镜像**

   ```bash
   docker load -i "F:\path\to\pytorch_pytorch_2.5.1-cuda12.4-cudnn9-devel.tar"
   
2. **根据 Dockerfile 创建 Docker 镜像**

   进入 Docker 构建目录：
   ```bash
   cd {此处为项目根路径}\MimicTalk\docker_build
   然后执行构建命令：
   docker build -t mimictalk:v1 .
   
3. **运行容器并映射目录**

   使用以下命令运行容器：
   ```bash
    docker run -it --gpus all -p 5000:5000 -v "{此处为项目根路径}\TFG:/workspace/TFG" -w /workspace/TFG mimictalk:v1
   
    export PYTHONPATH=/workspace/TFG:$PYTHONPATH
    pip install SpeechRecognition

    python app.py
    然后打开浏览器访问：http://127.0.0.1:5000

### 示例

训练
```
python inference/train_mimictalk_on_a_video.py
```

测试
```
python inference/mimictalk_infer.py  # infer the model
```

评估视频质量
```
python evaluate.py --generated_video output/output.mp4 --data_dir data/raw --output_js
```

感谢你使用我们的数字人视频生成系统！如有任何问题，请参考文档或联系支持团队。