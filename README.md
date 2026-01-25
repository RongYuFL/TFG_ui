# TFG 说话人脸生成对话系统

一个集成了 AI 对话、视频生成和模型训练的综合应用平台。通过 Flask Web UI 与 SyncTalk 深度学习模型结合，提供实时对话、虚拟人物视频生成等功能。

## 📋 功能特性

- **💬 智能对话系统** - 基于 GLM 的 AI 聊天和文本转语音（TTS）
- **🎬 虚拟人物视频生成** - 使用 SyncTalk 模型生成说话人脸视频
- **🧠 模型训练与管理** - 支持自定义数据集的模型训练
- **📊 性能指标评估** - 视频质量评估与对齐度检测
- **🎙️ 语音识别** - 集成 Vosk 离线语音识别
- **🐳 容器化部署** - 完整的 Docker 和 Docker Compose 支持

## 🏗️ 项目架构

```
用户界面 (Web UI)
        ↓
   Flask 后端
        ↓
  ┌─────┴─────┐
  ↓           ↓
对话系统    视频生成系统
  ↓           ↓
 GLM API    SyncTalk 模型
```

### 系统数据流

```
[用户交互]
    ↓
[前端 JavaScript 捕获表单数据]
    ↓
[使用 fetch 发送 POST 请求到 Flask]
    ↓
[Flask 路由处理并调用后端模块]
    ↓
[后端执行任务（生成视频/对话/训练）]
    ↓
[返回结果路径或数据到前端]
    ↓
[前端更新 UI 并展示结果]
```

## 📁 项目结构

```
My_TFG_ui/
├── app.py                          # Flask 主应用
├── requirements.txt                # Python 依赖
├── Dockerfile                      # UI 容器配置
├── docker-compose.yml              # 容器编排配置
├── README.md                       # 本文件
│
├── backend/                        # 后端核心模块
│   ├── chat_engine.py             # 对话引擎（GLM + TTS）
│   ├── video_generator.py         # 视频生成调用器
│   ├── model_trainer.py           # 模型训练调用器
│   ├── metrics.py                 # 性能评估指标
│   ├── SyncNetModel.py            # SyncNet 唇形检测模型
│   ├── SyncNetInstance.py         # SyncNet 推理实例
│   └── data/                      # 模型权重数据
│
├── templates/                      # HTML 前端模板
│   ├── index.html                 # 主页
│   ├── chat_system.html           # 聊天页面
│   ├── video_generation.html      # 视频生成页面
│   └── model_training.html        # 模型训练页面
│
├── static/                         # 静态资源
│   ├── css/                       # 样式文件
│   ├── videos/                    # 生成的视频存储
│   ├── audios/                    # 音频文件
│   ├── text/                      # 文本输入/输出
│   └── logs/                      # 日志文件
│
├── SyncTalk/                       # 视频生成核心模型
│   ├── main.py                    # 训练与推理主程序
│   ├── nerf_triplane/             # NeRF 三平面编码器
│   ├── model/                     # 预训练模型存储
│   ├── data/                      # 训练数据
│   ├── data_utils/                # 数据处理工具
│   ├── freqencoder/               # 频率编码器
│   ├── gridencoder/               # 网格编码器
│   ├── raymarching/               # 光线行进
│   └── shencoder/                 # 球谐编码器
│
├── vosk-model-small-cn-0.22/      # 离线语音识别模型
│   ├── am/                        # 声学模型
│   ├── conf/                      # 配置文件
│   ├── graph/                     # 解码图
│   └── ivector/                   # I-vector 特征提取
│
└── SyncTalk-Docker/               # Docker 部署说明
```

## 🚀 快速开始

### 本地运行

#### 前置条件
- Python 3.8+
- CUDA 11.8+（GPU 推理/训练可选）
- FFmpeg（音频处理）

#### 安装依赖

```bash
pip install -r requirements.txt
```

#### 配置环境变量

```bash
# 设置 GLM API 密钥（用于聊天和 TTS）
export ZHIPU_API_KEY=your_api_key_here
```

#### 启动应用

```bash
python app.py
```

访问应用：打开浏览器访问 **http://127.0.0.1:5000**

### 使用 Docker 运行

#### 前置条件
- Docker 与 Docker Compose v2
- NVIDIA Container Toolkit（使用 GPU 时需要）
- 可选：设置 `ZHIPU_API_KEY` 环境变量

#### 构建镜像

```bash
# 使用默认基础镜像
docker compose build

# 如遇网络限制，使用镜像源
docker compose build --build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.10-slim
```

#### 启动服务

```bash
# 启动 UI 服务
docker compose up -d ui

# 查看日志
docker compose logs -f ui

# 停止服务
docker compose down
```

访问应用：打开浏览器访问 **http://localhost:5001**

#### 环境变量配置

```bash
# 方式一：导出环境变量后启动
export ZHIPU_API_KEY=your_api_key_here
docker compose up -d ui

# 方式二：在 docker-compose.yml 中直接配置
# environment:
#   ZHIPU_API_KEY: your_api_key_here
```

## 📚 核心模块说明

### 1. 对话引擎 (`backend/chat_engine.py`)
- 集成 GLM 大语言模型进行多轮对话
- 支持流式响应（Server-Sent Events）
- 集成文本转语音（TTS）功能
- 支持语音识别（ASR）输入

**主要接口：**
- `chat_response(text: str) -> str` - 同步对话
- `stream_chat_response(text: str) -> Generator` - 流式对话

### 2. 视频生成 (`backend/video_generator.py`)
- 调用 SyncTalk 模型进行虚拟人物视频生成
- 支持多个预定义角色模型（May、Obama 等）
- 自动音频格式转换（MP3/M4A → WAV）
- 支持 GPU 加速推理

**主要接口：**
- `generate_video(audio_path, model_name, gpu_choice) -> str` - 生成视频
- `stream_generate_video(...) -> Generator` - 流式生成

### 3. 模型训练 (`backend/model_trainer.py`)
- 调用 SyncTalk 训练流程
- 支持自定义数据集
- 支持断点续训

**主要接口：**
- `train_model(config_dict, gpu_choice) -> None` - 开始训练

### 4. 性能指标 (`backend/metrics.py`)
- 唇形同步检测（使用 SyncNet）
- 视频质量评估（LPIPS、PSNR 等）
- 人脸检测与对齐

### 5. Vosk 语音识别
- 支持离线中文语音识别
- 低延迟实时转录
- 模型文件：`vosk-model-small-cn-0.22/`

## ⚙️ Flask 路由

| 路由 | 方法 | 功能 |
|------|------|------|
| `/` | GET | 主页面 |
| `/chat` | GET | 聊天页面 |
| `/video_generation` | GET | 视频生成页面 |
| `/model_training` | GET | 模型训练页面 |
| `/api/chat` | POST | 对话 API（支持流式） |
| `/api/generate_video` | POST | 生成视频 API（支持流式） |
| `/api/train_model` | POST | 训练模型 API（支持流式） |
| `/api/get_metrics` | POST | 获取性能指标 |

## 🐳 Docker 部署详解

### 容器结构

- **UI 容器** (`my_tfg_ui:latest`)
  - 运行 Flask 应用
  - 挂载 Docker socket，可调用宿主 Docker Daemon
  - 挂载本地 SyncTalk、static、vosk 模型目录

- **SyncTalk 容器** (`synctalk:latest`)
  - 按需由 UI 容器脚本启动
  - 执行视频生成与模型训练
  - 使用宿主 GPU 资源

### 文件挂载

| 容器内路径 | 宿主路径 | 用途 |
|-----------|---------|------|
| `/workspace/SyncTalk` | `./SyncTalk` | 模型与脚本 |
| `/workspace/static` | `./static` | 生成的视频、音频 |
| `/workspace/vosk-model` | `./vosk-model-small-cn-0.22` | 语音识别模型 |
| `/var/run/docker.sock` | `/var/run/docker.sock` | Docker 访问 |

### GPU 支持

容器自动检测并使用 GPU：

```bash
# 环境变量设置 GPU 可用
export NVIDIA_VISIBLE_DEVICES=all
docker compose up -d ui
```

前端可选择：`GPU0`、`GPU1` 或 `CPU`

## 📋 依赖说明

| 包名 | 版本 | 用途 |
|------|------|------|
| Flask | 3.0.3 | Web 框架 |
| PyTorch | 2.2.0+ | 深度学习框架 |
| OpenCV | 4.9.0+ | 图像处理 |
| NumPy | 1.24.0+ | 数值计算 |
| Vosk | 0.3.45+ | 语音识别 |
| zhipuai | 2.0.0+ | GLM API 调用 |
| pydub | 0.25.1+ | 音频处理 |
| scikit-image | 0.22.0+ | 图像算法 |
| pyiqa | 0.1.11+ | 图像质量评估 |

## 🔧 故障排除

### 视频生成失败
```
问题：SyncTalk 推理无输出
解决：检查 SyncTalk/model/<model_name>/checkpoints/ 是否存在权重文件
```

### 音频转换错误
```
问题：Cannot convert MP3 to WAV
解决：确认 ffmpeg 已安装
  - 本地：sudo apt-get install ffmpeg
  - Docker：已默认安装
```

### 聊天/TTS 不可用
```
问题：GLM API 调用失败
解决：
  1. 检查 ZHIPU_API_KEY 是否正确设置
  2. 确认网络连接
  export ZHIPU_API_KEY=your_key
  python app.py
```

### GPU 显存不足
```
问题：CUDA out of memory
解决：
  1. 使用 CPU 推理（选择 CPU 选项）
  2. 减少批处理大小
  3. 增加 GPU 显存或使用更强的 GPU
```

### Docker 容器无法访问宿主 Docker
```
问题：Cannot connect to Docker daemon
解决：确认 docker.sock 正确挂载
  - 检查权限：ls -l /var/run/docker.sock
  - 重新启动容器
```

## 📝 配置文件

### SyncTalk 训练配置
位置：`SyncTalk/scripts/train_*.sh`

示例配置参数：
- `--exp_name` - 实验名称
- `--dataset` - 数据集路径
- `--workspace` - 工作目录
- `--num_epochs` - 训练轮数
- `--lr` - 学习率

### Vosk 配置
- 模型路径：`vosk-model-small-cn-0.22/`
- 配置文件：`conf/model.conf`

## 📄 许可证

参考 `SyncTalk/LICENSE`
