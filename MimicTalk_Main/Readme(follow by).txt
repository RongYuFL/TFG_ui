Windows：
set PYTHONPATH=F:\money\vedio_talk\MimicTalk

linux：
export PYTHONPATH=/workspace/TFG:$PYTHONPATH
pip install SpeechRecognition
apt install -y espeak-ng
pip install gtts

一、封装遗漏的命令 (创建 v2)               注意这步为可选，不想新构建环境的话，跳过这步运行下一步

新建一个文件，命名为 Dockerfile_v2

# 1. 直接基于构建好的 v1 镜像开始
FROM mimictalk:v1

# 2. 补装系统级依赖 espeak-ng
# 注意：再次运行 apt update 是个好习惯，确保源索引是最新的
RUN apt-get update && apt-get install -y \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# 3. 补装 Python 库
RUN pip install \
    SpeechRecognition \
    gtts

# 4. (可选) 再次确保工作目录正确
WORKDIR /workspace/MimicTalk

# 5. 默认命令保持不变
CMD ["/bin/bash"]

最终运行下面的命令构建mimictalk:v2镜像就不需要每次输入二中的代码了，注意mimictalk:v2不会覆盖mimictalk:v1，会单独占用空间
docker build -t mimictalk:v2 -f Dockerfile_v2 .


二、若运行了第一步就不需要这步
每次打开容器依次运行下面的命令
export PYTHONPATH=/workspace/TFG:$PYTHONPATH
pip install SpeechRecognition
apt install -y espeak-ng
pip install gtts