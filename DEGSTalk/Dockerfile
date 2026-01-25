# DEGSTalk Dockerfile
# Based on CUDA 11.8 and Ubuntu 20.04

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.9 \
    python3.9-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    ninja-build \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Create symlinks for python
RUN ln -s /usr/bin/python3.9 /usr/bin/python && \
    ln -s /usr/bin/pip3 /usr/bin/pip

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Set working directory
WORKDIR /workspace

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies (excluding CUDA extensions)
RUN pip install --no-cache-dir \
    scikit-learn \
    configargparse \
    numpy==1.23.4 \
    pillow==9.5.0 \
    scipy \
    tensorboard \
    opencv-python \
    tensorboardX \
    pandas \
    tqdm \
    matplotlib \
    rich \
    packaging \
    face_alignment \
    python_speech_features \
    numba \
    resampy \
    soundfile \
    lpips \
    imageio-ffmpeg \
    plyfile \
    timm==0.9.16 \
    mediapipe \
    prettytable \
    protobuf==3.20.2 \
    librosa==0.10.1 \
    piq>=0.7.0 \
    pytorch-fid>=0.3.0 \
    scikit-image>=0.19.0

# Install PyTorch with CUDA 11.8
RUN pip install --no-cache-dir \
    torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch3D
RUN pip install --no-cache-dir "git+https://github.com/facebookresearch/pytorch3d.git"

# Install TensorFlow GPU
RUN pip install --no-cache-dir tensorflow-gpu==2.8.1

# Copy project files (excluding data and output)
COPY arguments/ ./arguments/
COPY assets/ ./assets/
COPY data_utils/ ./data_utils/
COPY gaussian_renderer/ ./gaussian_renderer/
COPY gridencoder/ ./gridencoder/
COPY lpipsPyTorch/ ./lpipsPyTorch/
COPY scene/ ./scene/
COPY submodules/ ./submodules/
COPY utils/ ./utils/
COPY scripts/ ./scripts/
COPY evaluation/ ./evaluation/
COPY api/ ./api/
COPY frontend/ ./frontend/
COPY *.py ./
COPY requirements.txt ./
COPY README.md ./

# Ensure submodules are initialized (if using git)
RUN if [ -d ".git" ]; then \
        git submodule update --init --recursive || true; \
    fi

# Install CUDA extensions
# diff-gaussian-rasterization
RUN if [ -d "submodules/diff-gaussian-rasterization" ]; then \
        cd submodules/diff-gaussian-rasterization && \
        pip install . && \
        cd ../..; \
    fi

# simple-knn
RUN if [ -d "submodules/simple-knn" ]; then \
        cd submodules/simple-knn && \
        pip install . && \
        cd ../..; \
    fi

# gridencoder
RUN if [ -d "gridencoder" ]; then \
        cd gridencoder && \
        pip install . && \
        cd ..; \
    fi

# Install PyTorch3D helper script dependencies if needed
RUN pip install --no-cache-dir fvcore iopath

# Create directories for data and output
RUN mkdir -p /workspace/data /workspace/output /workspace/assets

# Copy and set entrypoint script
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh && \
    chmod +x scripts/*.sh || true

# Set entrypoint
ENTRYPOINT ["docker-entrypoint.sh"]

# Set default command
CMD ["/bin/bash"]
