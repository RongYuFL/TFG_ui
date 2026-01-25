from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from werkzeug.utils import secure_filename
from pydub import AudioSegment
import os
import subprocess
import tempfile
from backend.video_generator import generate_video, stream_generate_video
from backend.model_trainer import train_model
from backend.chat_engine import chat_response, stream_chat_response

app = Flask(__name__)

# 简单的GPU参数映射（前端到脚本）
def _map_gpu_choice(gpu_choice: str) -> str:
    if not gpu_choice:
        return "GPU0"
    val = str(gpu_choice).upper()
    if val in ("GPU0", "GPU1", "CPU"):
        return val
    # 前端的 auto / multi 统一回退到 GPU0
    return "GPU0"


def _maybe_convert_audio_to_wav(path: str) -> str:
    """Convert mp3/m4a to wav so SyncTalk pipeline can consume it reliably."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.wav':
        return path

    if ext not in {'.mp3', '.m4a'}:
        return path

    wav_path = os.path.splitext(path)[0] + '.wav'

    try:
        subprocess.run(
            ['ffmpeg', '-y', '-i', path, wav_path],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return wav_path
    except Exception as exc:
        raise ValueError(f"音频格式转换失败，请确认 ffmpeg 可用: {exc}")


def _default_reference_video(model_param: str | None) -> str | None:
    if not model_param:
        return None
    folder = os.path.basename(os.path.normpath(model_param))
    return os.path.join('SyncTalk', 'data', folder, f'{folder}.mp4')


def _prepare_video_request(req):
    """Normalize request payload and persist uploaded audio."""
    os.makedirs('./static/audios', exist_ok=True)
    saved_audio_path = None
    if 'audio_file' in req.files:
        audio_file = req.files['audio_file']
        if audio_file and audio_file.filename:
            filename = secure_filename(audio_file.filename)
            name, ext = os.path.splitext(filename)
            filename = f"{int(__import__('time').time())}_{name}{ext}"
            save_path = os.path.join('static', 'audios', filename)
            audio_file.save(save_path)
            saved_audio_path = _maybe_convert_audio_to_wav(save_path)

    reference_video = req.form.get('reference_video') or req.form.get('gt_video')
    if not reference_video:
        reference_video = _default_reference_video(req.form.get('model_param'))

    # 前端勾选“生成评估指标”时才评估；未勾选则不评估
    eval_flag = bool(req.form.get('generate_metrics'))

    return {
        "model_name": req.form.get('model_name'),
        "model_param": req.form.get('model_param'),
        "ref_audio": saved_audio_path or req.form.get('ref_audio'),
        "gpu_choice": _map_gpu_choice(req.form.get('gpu_choice')),
        "target_text": req.form.get('target_text'),
        "reference_video": reference_video,
        "evaluate": eval_flag,
    }

# 首页
@app.route('/')
def index():
    return render_template('index.html')

# 视频生成界面
@app.route('/video_generation', methods=['GET', 'POST'])
def video_generation():
    if request.method == 'POST':
        data = _prepare_video_request(request)

        video_path = generate_video(data)
        # 前端使用的路径统一加前缀"/"并规范分隔符
        if isinstance(video_path, str):
            video_path = "/" + video_path.replace("\\", "/")
        return jsonify({'status': 'success', 'video_path': video_path})

    return render_template('video_generation.html')


@app.route('/video_generation/stream', methods=['POST'])
def video_generation_stream():
    data = _prepare_video_request(request)

    def _event_stream():
        yield from stream_generate_video(data)

    return Response(stream_with_context(_event_stream()), mimetype='text/plain')


@app.route('/api/models', methods=['GET'])
def list_models():
    base_dir = os.path.join('SyncTalk', 'model')
    try:
        models = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    except FileNotFoundError:
        models = []
    return jsonify({'models': sorted(models)})


# 模型训练界面
@app.route('/model_training', methods=['GET', 'POST'])
def model_training():
    if request.method == 'POST':
        # 是否生成训练日志
        generate_log = bool(request.form.get('generate_log'))

        data = {
            "model_choice": request.form.get('model_choice'),
            "ref_video": request.form.get('ref_video'),
            "gpu_choice": _map_gpu_choice(request.form.get('gpu_choice')),
            "epoch": request.form.get('epoch'),
            "custom_params": request.form.get('custom_params'),
            "generate_log": generate_log,
        }

        video_path = train_model(data)
        video_path = "/" + video_path.replace("\\", "/")

        return jsonify({'status': 'success', 'video_path': video_path})

    return render_template('model_training.html')


# 实时对话系统界面
@app.route('/chat_system', methods=['GET', 'POST'])
def chat_system():
    if request.method == 'POST':
        reference_video = request.form.get('reference_video') or request.form.get('gt_video')
        if not reference_video:
            reference_video = _default_reference_video(request.form.get('model_param'))

        data = {
            "model_name": request.form.get('model_name'),
            "model_param": request.form.get('model_param'),
            "voice_clone": request.form.get('voice_clone'),
            "api_choice": request.form.get('api_choice') or 'zhipu',
            "reference_video": reference_video,
        }

        video_path = chat_response(data)
        video_path = "/" + video_path.replace("\\", "/")

        return jsonify({'status': 'success', 'video_path': video_path})

    return render_template('chat_system.html')

@app.route('/save_audio', methods=['POST'])
def save_audio():
    if 'audio' not in request.files:
        return jsonify({'status': 'error', 'message': '没有音频文件'})
    
    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({'status': 'error', 'message': '没有选择文件'})
    
    os.makedirs('./static/audios', exist_ok=True)

    # 先暂存上传文件，再转换为 16k 单声道 PCM WAV，便于 Vosk 识别
    fd, temp_path = tempfile.mkstemp(prefix='upload_', suffix='.tmp')
    os.close(fd)
    target_path = './static/audios/input.wav'

    try:
        audio_file.save(temp_path)

        try:
            audio = AudioSegment.from_file(temp_path)

            # 提升录音音量：将整体响度归一到约 -14 dBFS，便于 Vosk 识别
            try:
                target_dbfs = -14.0
                change_db = target_dbfs - audio.dBFS
                audio = audio.apply_gain(change_db)
            except Exception:
                # 若无法获取 dBFS（极短静音等），则跳过增益处理
                pass
        except Exception as exc:
            return jsonify({'status': 'error', 'message': f'无法解析音频: {exc}'})

        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(target_path, format='wav')
    except Exception as exc:
        return jsonify({'status': 'error', 'message': f'保存或转换音频失败: {exc}'})
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    return jsonify({'status': 'success', 'message': '音频保存成功', 'path': target_path})


@app.route('/chat_system/stream', methods=['POST'])
def chat_system_stream():
    reference_video = request.form.get('reference_video') or request.form.get('gt_video')
    if not reference_video:
        reference_video = _default_reference_video(request.form.get('model_param'))

    data = {
        "model_name": request.form.get('model_name'),
        "model_param": request.form.get('model_param'),
        "voice_clone": request.form.get('voice_clone'),
        "api_choice": request.form.get('api_choice'),
        "gpu_choice": _map_gpu_choice(request.form.get('gpu_choice')),
        "reference_video": reference_video,
        "gt_video": request.form.get('gt_video'),
    }

    def _event_stream():
        yield from stream_chat_response(data)

    return Response(stream_with_context(_event_stream()), mimetype='text/plain')


if __name__ == '__main__':
    app.run(debug=True, port = 5001)
