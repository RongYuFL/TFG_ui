import os
import json
import vosk  # 用于离线语音识别
import shutil
from zhipuai import ZhipuAI # 用于大模型 和 TTS
from pydub import AudioSegment
from backend.video_generator import generate_video, stream_generate_video

# --- 全局加载 Vosk 模型 (一次性加载，效率高) ---
MODEL_PATH = "vosk-model-small-cn-0.22"
if not os.path.exists(MODEL_PATH):
    print(f"错误：Vosk 模型文件夹 '{MODEL_PATH}' 不存在。")
    print(f"请从 https://alphacephei.com/vosk/models 下载中文模型并解压到当前目录。")
    exit(1)

print(f"正在加载 Vosk 模型，请稍候...")
model = vosk.Model(MODEL_PATH)
vosk_recognizer = vosk.KaldiRecognizer(model, 16000)
print("Vosk 模型加载完成。")

default_audio_path = "./static/audios/nomoney.mp3"

def chat_response(data):
    """
    模拟实时对话系统视频生成逻辑。
    """
    print("[backend.chat_engine] 收到数据：")
    for k, v in data.items():
        print(f"  {k}: {v}")
    
    input_audio = "./static/audios/input.wav"
    input_text = "./static/text/input.txt"
    os.makedirs("./static/text", exist_ok=True)
    
    text = audio_to_text(input_audio, input_text)
    
    if not text:
        print("语音识别失败，将使用默认回复。")
        default_output_text_path = "./static/text/default_output.txt"
        get_ai_response(None, default_output_text_path, None, None, default_response=True)
        audio_output_path = "./static/audios/output.wav"
        text_to_speech(default_output_text_path, audio_output_path)

        video_data = {
            'model_name': data.get('model_name'),
            'model_param': data.get('model_param'),
            'ref_audio': audio_output_path,
            'gpu_choice': data.get('gpu_choice'),
            'evaluate': False,
            'reference_video': data.get('reference_video') or data.get('gt_video'),
            'gt_video': data.get('gt_video')
        }
        video_path = generate_video(video_data)
        return video_path

    output_text = "./static/text/output.txt"
    api_key = os.getenv("ZHIPU_API_KEY") 
    model_name = "glm-4-plus"
    get_ai_response(input_text, output_text, api_key, model_name)

    audio_output_path = "./static/audios/output.wav"
    text_to_speech(output_text, audio_output_path)

    video_data = {
        'model_name': data.get('model_name'),
        'model_param': data.get('model_param'),
        'ref_audio': audio_output_path,
        'gpu_choice': data.get('gpu_choice'),
        'evaluate': False,
        'reference_video': data.get('reference_video') or data.get('gt_video'),
        'gt_video': data.get('gt_video')
    }

    video_path = generate_video(video_data)
    print(f"[backend.chat_engine] 生成视频路径：{video_path}")
    return video_path


def stream_chat_response(data):
    """Run chat pipeline then stream SyncTalk generation logs to frontend.
    This function avoids fabricating logs and only streams the underlying
    `run_synctalk.sh` output via `stream_generate_video`.
    """
    # 语音识别与文本生成（同步执行，不进行流式输出）
    input_audio = "./static/audios/input.wav"
    input_text = "./static/text/input.txt"
    os.makedirs("./static/text", exist_ok=True)

    text = audio_to_text(input_audio, input_text)

    if not text:
        default_output_text_path = "./static/text/default_output.txt"
        get_ai_response(None, default_output_text_path, None, None, default_response=True)
        audio_output_path = "./static/audios/output.wav"
        text_to_speech(default_output_text_path, audio_output_path)

        video_data = {
            'model_name': data.get('model_name'),
            'model_param': data.get('model_param'),
            'ref_audio': audio_output_path,
            'gpu_choice': data.get('gpu_choice'),
            'evaluate': False,
            'reference_video': data.get('reference_video') or data.get('gt_video'),
            'gt_video': data.get('gt_video')
        }

        # 仅流式输出 SyncTalk 的控制台内容
        for chunk in stream_generate_video(video_data):
            yield chunk
        return

    # 正常对话管线
    output_text = "./static/text/output.txt"
    api_key = os.getenv("ZHIPU_API_KEY")
    model_name = "glm-4-plus"
    get_ai_response(input_text, output_text, api_key, model_name)

    audio_output_path = "./static/audios/output.wav"
    text_to_speech(output_text, audio_output_path)

    video_data = {
        'model_name': data.get('model_name'),
        'model_param': data.get('model_param'),
        'ref_audio': audio_output_path,
        'gpu_choice': data.get('gpu_choice'),
        'evaluate': False,
        'reference_video': data.get('reference_video') or data.get('gt_video'),
        'gt_video': data.get('gt_video')
    }

    for chunk in stream_generate_video(video_data):
        yield chunk


def audio_to_text(input_audio, input_text):
    """
    使用 Vosk 离线引擎将音频文件转换为文本。
    """
    try:
        audio = AudioSegment.from_file(input_audio)
        audio = audio.set_frame_rate(16000).set_channels(1)
        
        vosk_recognizer.AcceptWaveform(audio.raw_data)
        result_json = vosk_recognizer.FinalResult()
        result_dict = json.loads(result_json)
        text = result_dict.get('text', '').strip()
        
        vosk_recognizer.Reset()
        
        if not text:
            print("Vosk 未能识别任何内容。")
            return None
        
        with open(input_text, 'w', encoding='utf-8') as f:
            f.write(text)
            
        print(f"Vosk 识别完成！结果: {text}")
        return text

    except FileNotFoundError:
        print(f"音频文件不存在: {input_audio}")
        return None
    except Exception as e:
        print(f"Vosk 识别或音频处理发生错误: {e}")
        return None


def get_ai_response(input_text, output_text, api_key, model, default_response=False):
    if default_response:
        output = "对不起，我没有听清楚，可以再说一遍吗？"
        with open(output_text, 'w', encoding='utf-8') as file:
            file.write(output)
        return output

    client = ZhipuAI(api_key=api_key)
    with open(input_text, 'r', encoding='utf-8') as file:
        content = file.read().strip()
        
        if not content:
            return get_ai_response(None, output_text, None, None, default_response=True)
            
        print("[LLM] User input:", content)

    system_prompt = "你是一个AI助手。请以简短、口语化的风格回答问题，就像在进行日常对话。保持回答亲切自然，长度尽量不要超过三句话。"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt}, # 扮演角色
                {"role": "user", "content": content}          # 用户的提问
            ]
        )
        
        output = response.choices[0].message.content
    except Exception as e:
        print("[LLM] Error:", e)
        output = "我现在暂时无法连接大模型，但我已经收到你的话了。"

    with open(output_text, 'w', encoding='utf-8') as file:
        file.write(output)
        
    print("[LLM] Model output:")
    print(output)
    return output



def text_to_speech(input_text_path, output_audio_path):
    """
    使用 ZhipuAI 在线服务将文本转换为语音。
    """
    with open(input_text_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        
    if not text:
        print("[TTS] Empty text, skip TTS")
        return

    try:
        print(f"[TTS] 正在使用 ZhipuAI 生成语音...")
        client = ZhipuAI(api_key=os.getenv("ZHIPU_API_KEY"))

        response = client.audio.speech(
            model="glm-tts",
            voice="female",
            input=text,
            response_format="wav",
            encode_format="base64",
        )
        
        # 将智谱返回的音频流写入文件
        response.stream_to_file(output_audio_path)
        print(f"[TTS] Audio saved to: {output_audio_path}")
        
    except Exception as e:
        print(f"[TTS] An error occurred during TTS generation: {e}")
        print("[TTS] FALLBACK: Attempting to use default error audio.")
        
        if os.path.exists(default_audio_path):
            try:
                # 复制预先准备好的默认文件到目标路径
                shutil.copy(default_audio_path, output_audio_path)
                print(f"[TTS] Fallback successful: Copied default audio to {output_audio_path}")
            except Exception as copy_e:
                print(f"[TTS] CRITICAL ERROR: Failed to copy default audio file: {copy_e}")
        else:
            print(f"[TTS] CRITICAL ERROR: Default audio file not found at '{default_audio_path}'. Cannot create fallback audio.")