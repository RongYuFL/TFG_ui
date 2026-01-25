import os
import json
import subprocess
import threading
import queue
import time
import torch
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
from flask import Flask, request, jsonify, send_file, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename
import evaluate


app = Flask(__name__)
CORS(app) 

# 配置
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output'
DATA_FOLDER = 'data'
ALLOWED_EXTENSIONS = {'mp4', 'wav', 'mp3', 'avi', 'mov'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 创建必要的目录
for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, DATA_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# 使用本地训练的模型，无需外部服务配置

# 训练任务队列
training_queue = queue.Queue()
training_status = {}

# 日志配置
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'cuda_available': torch.cuda.is_available(),
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    })


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """上传视频文件"""
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # 创建以文件名（不含扩展名）命名的目录
        name = Path(filename).stem
        save_dir = os.path.join(DATA_FOLDER, name)
        os.makedirs(save_dir, exist_ok=True)
        
        filepath = os.path.join(save_dir, filename)
        file.save(filepath)
        
        return jsonify({
            'message': '文件上传成功',
            'filename': filename,
            'path': filepath,
            'dataset_name': name
        })
    
    return jsonify({'error': '不支持的文件类型'}), 400


@app.route('/api/preprocess', methods=['POST'])
def preprocess_video():
    """预处理视频"""
    data = request.json
    dataset_name = data.get('dataset_name')
    
    if not dataset_name:
        return jsonify({'error': '缺少dataset_name参数'}), 400
    
    video_path = os.path.join(DATA_FOLDER, dataset_name, f'{dataset_name}.mp4')
    
    if not os.path.exists(video_path):
        return jsonify({'error': '视频文件不存在'}), 404
    
    try:
        # 调用预处理脚本
        cmd = ['python', 'data_utils/process.py', video_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        
        if result.returncode == 0:
            return jsonify({
                'message': '预处理完成',
                'output': result.stdout
            })
        else:
            return jsonify({
                'error': '预处理失败',
                'output': result.stderr
            }), 500
    except subprocess.TimeoutExpired:
        return jsonify({'error': '预处理超时'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def start_training():
    """开始训练"""
    data = request.json
    dataset_name = data.get('dataset_name')
    project_name = data.get('project_name', dataset_name)
    gpu_id = data.get('gpu_id', 0)
    
    if not dataset_name:
        return jsonify({'error': '缺少dataset_name参数'}), 400
    
    task_id = f"train_{dataset_name}_{int(time.time())}"
    
    # 创建训练任务
    training_status[task_id] = {
        'status': 'queued',
        'progress': 0,
        'message': '训练任务已加入队列',
        'start_time': datetime.now().isoformat()
    }
    
    # 在后台线程中执行训练
    thread = threading.Thread(
        target=run_training,
        args=(task_id, dataset_name, project_name, gpu_id)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'message': '训练任务已启动',
        'task_id': task_id
    })


def run_training(task_id, dataset_name, project_name, gpu_id):
    """执行训练任务"""
    try:
        training_status[task_id]['status'] = 'running'
        training_status[task_id]['message'] = '训练进行中...'
        training_status[task_id]['stage'] = '准备中'
        
        dataset_path = os.path.join(DATA_FOLDER, dataset_name)
        output_path = os.path.join(OUTPUT_FOLDER, project_name)
        
        # 检查数据集是否存在
        if not os.path.exists(dataset_path):
            training_status[task_id]['status'] = 'failed'
            training_status[task_id]['message'] = f'数据集路径不存在: {dataset_path}'
            return
        
        # 检查预处理是否完成
        transforms_file = os.path.join(dataset_path, 'transforms.json')
        if not os.path.exists(transforms_file):
            training_status[task_id]['status'] = 'failed'
            training_status[task_id]['message'] = '预处理未完成，请先运行预处理'
            return
        
        # 根据操作系统选择训练脚本
        import platform
        if platform.system() == 'Windows':
            cmd = ['scripts\\train_xx.bat', dataset_path, output_path, str(gpu_id)]
        else:
            cmd = ['bash', 'scripts/train_xx.sh', dataset_path, output_path, str(gpu_id)]
        
        logger.info(f"开始训练: {' '.join(cmd)}")
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=os.getcwd()
        )
        
        # 实时读取输出并更新状态
        current_stage = '初始化'
        for line in process.stdout:
            line = line.strip()
            if line:
                training_status[task_id]['message'] = line
                
                # 检测训练阶段
                if 'mouth' in line.lower() and 'train' in line.lower():
                    current_stage = '训练Mouth模型'
                    training_status[task_id]['stage'] = current_stage
                    training_status[task_id]['progress'] = 10
                elif 'face' in line.lower() and 'train' in line.lower():
                    current_stage = '训练Face模型'
                    training_status[task_id]['stage'] = current_stage
                    training_status[task_id]['progress'] = 40
                elif 'fuse' in line.lower() and 'train' in line.lower():
                    current_stage = '训练Fuse模型'
                    training_status[task_id]['stage'] = current_stage
                    training_status[task_id]['progress'] = 70
                elif 'synthesize' in line.lower() or 'eval' in line.lower():
                    current_stage = '测试推理'
                    training_status[task_id]['stage'] = current_stage
                    training_status[task_id]['progress'] = 90
                
                # 尝试提取迭代信息
                import re
                iter_match = re.search(r'iteration[:\s]+(\d+)', line, re.IGNORECASE)
                if iter_match:
                    try:
                        iteration = int(iter_match.group(1))
                        # 根据阶段估算总进度
                        if current_stage == '训练Mouth模型':
                            training_status[task_id]['progress'] = min(10 + int(iteration / 30000 * 30), 40)
                        elif current_stage == '训练Face模型':
                            training_status[task_id]['progress'] = min(40 + int(iteration / 30000 * 30), 70)
                        elif current_stage == '训练Fuse模型':
                            training_status[task_id]['progress'] = min(70 + int(iteration / 30000 * 20), 90)
                    except:
                        pass
        
        process.wait()
        
        if process.returncode == 0:
            # 检查checkpoint是否存在
            checkpoint_path = os.path.join(output_path, 'chkpnt_fuse_latest.pth')
            if os.path.exists(checkpoint_path):
                training_status[task_id]['status'] = 'completed'
                training_status[task_id]['progress'] = 100
                training_status[task_id]['stage'] = '训练完成'
                training_status[task_id]['message'] = '训练完成！模型已保存'
            else:
                training_status[task_id]['status'] = 'failed'
                training_status[task_id]['message'] = '训练完成但未找到最终checkpoint'
        else:
            training_status[task_id]['status'] = 'failed'
            training_status[task_id]['message'] = f'训练失败，退出码: {process.returncode}'
    
    except Exception as e:
        logger.error(f"训练异常: {str(e)}", exc_info=True)
        training_status[task_id]['status'] = 'failed'
        training_status[task_id]['message'] = f'训练出错: {str(e)}'


@app.route('/api/train/status/<task_id>', methods=['GET'])
def get_training_status(task_id):
    """获取训练状态"""
    if task_id not in training_status:
        return jsonify({'error': '任务不存在'}), 404
    
    return jsonify(training_status[task_id])


@app.route('/api/inference', methods=['POST'])
def inference():
    """推理生成视频"""
    data = request.json
    dataset_name = data.get('dataset_name')
    project_name = data.get('project_name', dataset_name)
    audio_file = data.get('audio_file')  # 音频文件路径或特征文件
    
    if not dataset_name:
        return jsonify({'error': '缺少dataset_name参数'}), 400
    
    try:
        dataset_path = os.path.join(DATA_FOLDER, dataset_name)
        model_path = os.path.join(OUTPUT_FOLDER, project_name)
        
        # 构建推理命令
        cmd = ['python', 'synthesize_fuse.py', 
               '-S', dataset_path, 
               '-M', model_path,
               '--eval']
        
        if audio_file:
            cmd.extend(['--audio', audio_file])
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        
        if result.returncode == 0:
            # 查找生成的视频文件
            video_path = os.path.join(model_path, 'test', 'ours_None', 'renders', 'out_with_audio.mp4')
            if os.path.exists(video_path):
                return jsonify({
                    'message': '推理完成',
                    'video_path': video_path
                })
            else:
                return jsonify({
                    'message': '推理完成，但未找到输出视频',
                    'output': result.stdout
                })
        else:
            return jsonify({
                'error': '推理失败',
                'output': result.stderr
            }), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/inference/video/<path:video_path>', methods=['GET'])
def get_inference_video(video_path):
    """获取推理生成的视频"""
    # 处理路径分隔符
    video_path = video_path.replace('/', os.sep)
    full_path = os.path.join(OUTPUT_FOLDER, video_path)
    
    # 安全检查：确保路径在OUTPUT_FOLDER内
    full_path = os.path.abspath(full_path)
    output_folder_abs = os.path.abspath(OUTPUT_FOLDER)
    if not full_path.startswith(output_folder_abs):
        return jsonify({'error': '无效的路径'}), 403
    
    if os.path.exists(full_path):
        return send_file(full_path, mimetype='video/mp4')
    return jsonify({'error': '视频不存在'}), 404


@app.route('/api/audio/process', methods=['POST'])
def process_audio():
    """处理音频文件（提取特征用于推理）"""
    if 'file' not in request.files:
        return jsonify({'error': '没有音频文件'}), 400
    
    file = request.files['file']
    audio_extractor = request.form.get('extractor', 'deepspeech')  # deepspeech 或 hubert
    
    try:
        # 保存上传的音频文件
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # 提取音频特征
        if audio_extractor == 'deepspeech':
            # 调用DeepSpeech特征提取
            cmd = ['python', 'data_utils/deepspeech_features/extract_ds_features.py', 
                   '--input', filepath]
        elif audio_extractor == 'hubert':
            # 调用HuBERT特征提取
            cmd = ['python', 'data_utils/hubert.py', '--wav', filepath]
        else:
            return jsonify({'error': '不支持的音频提取器'}), 400
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            # 查找生成的特征文件
            base_name = Path(filepath).stem
            feature_file = filepath.replace('.wav', f'_{audio_extractor[0] if audio_extractor == "deepspeech" else "hu"}.npy')
            feature_file = os.path.join(DATA_FOLDER, base_name, f'aud_{"ds" if audio_extractor == "deepspeech" else "hu"}.npy')
            
            if os.path.exists(feature_file):
                return jsonify({
                    'message': '音频处理完成',
                    'feature_file': feature_file,
                    'extractor': audio_extractor
                })
            else:
                return jsonify({
                    'message': '音频处理完成，但未找到特征文件',
                    'output': result.stdout
                })
        else:
            return jsonify({
                'error': '音频处理失败',
                'output': result.stderr
            }), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/audio/file/<filename>', methods=['GET'])
def get_audio_file(filename):
    """获取音频文件"""
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if os.path.exists(filepath):
        return send_file(filepath, mimetype='audio/wav')
    return jsonify({'error': '音频文件不存在'}), 404


@app.route('/api/chat', methods=['POST'])
def chat():
    """实时对话接口 - 使用本地训练的模型生成视频"""
    data = request.json
    message = data.get('message', '')
    dataset_name = data.get('dataset_name')
    project_name = data.get('project_name', dataset_name)
    
    if not message:
        return jsonify({'error': '缺少消息内容'}), 400
    
    if not dataset_name:
        return jsonify({'error': '缺少模型名称'}), 400
    
    try:
        # 生成对话回复（可以集成LLM，这里使用简单回复）
        response_text = generate_chat_response(message)
        
        # 将回复文本转换为音频特征（使用训练好的模型）
        # 这里需要先将文本转为语音，然后提取特征
        # 简化处理：使用预处理的音频特征
        
        # 查找模型的音频特征文件
        dataset_path = os.path.join(DATA_FOLDER, dataset_name)
        model_path = os.path.join(OUTPUT_FOLDER, project_name)
        
        # 检查模型是否存在
        checkpoint_path = os.path.join(model_path, 'chkpnt_fuse_latest.pth')
        if not os.path.exists(checkpoint_path):
            return jsonify({'error': '模型未训练完成'}), 404
        
        # 使用训练数据的音频特征进行推理（实际应用中应该将文本转为音频）
        # 这里返回一个提示，实际需要集成TTS服务将文本转为音频
        return jsonify({
            'response': response_text,
            'message': '需要使用TTS将文本转为音频后，调用推理接口生成视频',
            'suggestion': '请先使用 /api/inference 接口，传入音频特征文件'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def generate_chat_response(message):
    """生成对话回复（可以集成LLM）"""
    # 简单的回复逻辑，可以替换为实际的LLM API调用
    # 实际部署时可以集成GPT、文心一言等
    responses = [
        "这是一个很好的问题！",
        "我理解您的意思。",
        "让我想想...",
        "根据我的理解，..."
    ]
    import random
    return random.choice(responses) + " " + message


@app.route('/api/models', methods=['GET'])
def list_models():
    """列出所有已训练的模型"""
    models = []
    if os.path.exists(OUTPUT_FOLDER):
        for item in os.listdir(OUTPUT_FOLDER):
            model_path = os.path.join(OUTPUT_FOLDER, item)
            if os.path.isdir(model_path):
                # 检查是否有checkpoint
                checkpoint_path = os.path.join(model_path, 'chkpnt_fuse_latest.pth')
                models.append({
                    'name': item,
                    'path': model_path,
                    'trained': os.path.exists(checkpoint_path)
                })
    
    return jsonify({'models': models})


@app.route('/api/evaluate', methods=['POST'])
def evaluate_videos():
    """评估视频指标"""
    if 'pred_video' not in request.files or 'truth_video' not in request.files:
        return jsonify({'error': '需要上传预测视频和真实视频'}), 400
    
    pred_file = request.files['pred_video']
    truth_file = request.files['truth_video']
    
    # 获取要计算的指标
    metrics = request.form.get('metrics', 'niqe,psnr,ssim,fid,lse_c,lse_d').split(',')
    metrics = [m.strip() for m in metrics if m.strip()]
    
    try:
        # 保存上传的视频
        pred_filename = secure_filename(pred_file.filename)
        truth_filename = secure_filename(truth_file.filename)
        
        pred_path = os.path.join(UPLOAD_FOLDER, f'eval_pred_{pred_filename}')
        truth_path = os.path.join(UPLOAD_FOLDER, f'eval_truth_{truth_filename}')
        
        pred_file.save(pred_path)
        truth_file.save(truth_path)
        
        # 调用评估脚本
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from evaluation.evaluate_metrics import evaluate_videos
        
        logger.info(f"开始评估: {pred_path} vs {truth_path}")
        logger.info(f"指标: {metrics}")
        
        results = evaluate_videos(pred_path, truth_path, metrics)
        
        # 清理临时文件
        try:
            os.remove(pred_path)
            os.remove(truth_path)
        except:
            pass
        
        return jsonify({
            'message': '评估完成',
            'results': results
        })
    
    except Exception as e:
        logger.error(f"评估出错: {str(e)}", exc_info=True)
        return jsonify({'error': f'评估失败: {str(e)}'}), 500


if __name__ == '__main__':
    # 从环境变量读取端口，默认5000
    port = int(os.getenv('FLASK_PORT', 5000))
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    debug = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    
    print(f"启动API服务器: http://{host}:{port}")
    print(f"前端请访问: frontend/index.html")
    print(f"如果端口被占用，请设置环境变量 FLASK_PORT=其他端口号")
    
    app.run(host=host, port=port, debug=debug, threaded=True)
