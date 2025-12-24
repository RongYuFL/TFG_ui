# 说话人脸生成对话系统

## 系统流程

```
[用户点击“生成视频”按钮]
        ↓
[前端 JS 捕获表单数据并用 fetch 发送 POST 请求]
        ↓
[Flask 路由接收 request.form]
        ↓
[调用 backend/video_generator.py 中的函数 generate_video()]
        ↓
[后端函数返回生成视频的路径]
        ↓
[Flask 把路径以 JSON 形式返回给前端]
        ↓
[前端 JS 接收到路径 → 替换 <video> 标签的 src → 自动播放视频]
```

## 核心模块
- **训练后端**: `./backend/model_trainer.py` - 负责调用模型执行训练任务
- **推理后端**: `./backend/video_generator.py` - 负责调用模型执行视频生成推理

## Demo 使用方法

1. 安装依赖：
   ```bash
   pip install flask
   ```

2. 启动应用：
   ```bash
   python app.py
   ```

3. 访问应用：
   打开 http://127.0.0.1:5000

4. 点击探索功能

## Docker 部署

本项目提供两种容器化方式：

- 单容器（推荐）：UI 容器内调用宿主 Docker Daemon，按需启动 SyncTalk 推理/训练容器。
- 双容器：通过 docker compose 同时构建 UI 与 SyncTalk 镜像，UI 通过脚本启动 SyncTalk 容器执行具体任务。

### 准备条件
- 安装 Docker 与 Docker Compose v2
- 主机已正确安装 NVIDIA 容器运行时（使用 GPU 推理/训练时需要）
- 可选：设置环境变量 `ZHIPU_API_KEY`（用于聊天与 TTS）

### 构建镜像

```bash
# 默认使用 Docker Hub 的基础镜像
docker compose build

# 如遇网络限制（无法访问 registry-1.docker.io），可使用镜像源：
# 通过构建参数覆盖基础镜像为 Google 镜像
docker compose build --build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.10-slim
```

此命令会：
- 构建 UI 镜像 `my_tfg_ui:latest`
- 同时构建 SyncTalk 镜像 `synctalk:latest`（供脚本调用）

### 启动 UI 服务

```bash
docker compose up -d ui
```

访问：
- 浏览器打开 http://localhost:5001

### 必需挂载与说明
- 通过 compose 已将本地 `./SyncTalk`、`./static`、`./vosk-model-small-cn-0.22` 挂载到容器：
        - 训练/推理生成的模型与数据保存在本地 `SyncTalk/model`、`SyncTalk/data`
        - 生成的视频在 `static/videos`
- UI 容器挂载了 `/var/run/docker.sock`，用于脚本 `SyncTalk/run_synctalk.sh` 在宿主上启动 `synctalk:latest` 容器。

### GPU 使用
脚本会根据前端传入的 `GPU0/GPU1/CPU` 自动设置 Docker 的 `--gpus` 参数。确保宿主机可用 GPU，并已安装 NVIDIA Container Toolkit。

### 常见依赖
- UI 镜像中已安装：`ffmpeg`、OpenCV 运行库、Docker CLI。
- Python 依赖来自根目录 `requirements.txt`。
- 若开启指标中的 LSE（唇形同步）需要 `dlib` 及其模型文件 `backend/data/shape_predictor_68_face_landmarks.dat`，默认未启用时不影响使用。

### 快速排错
- 若 SyncTalk 推理无输出，请检查 `SyncTalk/model/<your_model>/checkpoints/` 是否存在权重文件。
- 若音频转换失败，请确认 `ffmpeg` 已在 UI 容器中可用（已默认安装）。
- 若聊天/TTS失败，请在启动前导出 `ZHIPU_API_KEY`：
        ```bash
        export ZHIPU_API_KEY=your_key_here
        docker compose up -d ui
        ```
