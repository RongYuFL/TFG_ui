# UI + Orchestrator container for My_TFG_ui
# Base: lightweight Python with ffmpeg and Docker CLI to launch SyncTalk jobs
# Allow overriding base image to use mirrors when Docker Hub is blocked
ARG BASE_IMAGE=python:3.10-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai

# System deps: ffmpeg for audio convert, libgl for OpenCV, docker CLI
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    ca-certificates \
    curl \
    gnupg \
    docker.io \
    && rm -rf /var/lib/apt/lists/*

# Docker CLI provided via apt (docker.io); no daemon needed in container

WORKDIR /workspace

RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Copy project files
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure scripts are executable
RUN chmod +x SyncTalk/run_synctalk.sh

# Expose Flask port
EXPOSE 5001

# Start with gunicorn for production
CMD ["bash", "-lc", "gunicorn -w 2 -b 0.0.0.0:5001 app:app"]
