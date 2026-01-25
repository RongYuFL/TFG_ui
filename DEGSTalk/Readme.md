### 0.准备

```bash
cd <项目目录>
pip install -r requirements.txt
```

### 1. 构建镜像

```bash
docker-compose build
```

或者使用 Makefile：

```bash
make build
```

### 2. 启动容器

```bash
docker-compose up -d
```

或者：

```bash
make up
```

### 3. 进入容器

```bash
docker-compose exec degstalk bash
```

或者：

```bash
make shell
```

### 4. 在容器内准备数据

```bash
# 下载模型文件
bash scripts/docker_prepare.sh

# 下载 3DMM 模型（需要手动）
# 1. 从 https://faces.dmi.unibas.ch/bfm/main.php?nav=1-1-0&id=details 下载
# 2. 复制到宿主机 data_utils/face_tracking/3DMM/ 目录
# 3. 在容器内运行：
python data_utils/face_tracking/convert_BFM.py
```

### 5. 处理视频和训练

```bash
# 处理视频
python data_utils/process.py data/<ID>/<ID>.mp4

# 训练
bash scripts/train_xx.sh data/<ID> output/<project_name> 0
```

以下目录会自动挂载到宿主机：
- `./data` → 输入数据
- `./output` → 输出结果  
- `./assets` → 模型文件

## 访问 TensorBoard

TensorBoard 端口已映射到 `localhost:6006`，在浏览器中打开：
```
http://localhost:6006
```