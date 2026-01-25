"""
DEGSTalk Gradio Web界面 (兼容Gradio 3.50.2)
使用Gradio创建美观易用的Web界面
"""

import gradio as gr
import requests
import os
import json
import time
from pathlib import Path
import threading

# API服务器地址
API_BASE_URL = os.getenv('API_BASE_URL', 'http://localhost:5000/api')

# 全局变量
current_task_id = None
training_thread = None


def check_api_health():
    """检查API服务器状态"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return f" API服务器正常 | GPU可用: {'是' if data.get('cuda_available') else '否'}"
        else:
            return " API服务器响应异常"
    except Exception as e:
        return f" 无法连接到API服务器: {str(e)}"


def upload_video(file):
    """上传视频文件"""
    if file is None:
        return None, "请选择视频文件"
    
    try:
        # Gradio 3.x返回的是文件路径字符串或文件对象
        file_path = file.name if hasattr(file, 'name') else str(file)
        
        with open(file_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=300)
        
        if response.status_code == 200:
            data = response.json()
            return data.get('dataset_name'), f" 上传成功: {data.get('filename')}"
        else:
            error = response.json().get('error', '上传失败')
            return None, f" {error}"
    except Exception as e:
        return None, f" 上传出错: {str(e)}"


def preprocess_video(dataset_name):
    """预处理视频"""
    if not dataset_name:
        return "请先上传视频文件"
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/preprocess",
            json={'dataset_name': dataset_name},
            timeout=3600
        )
        
        if response.status_code == 200:
            return " 预处理完成！可以开始训练了"
        else:
            error = response.json().get('error', '预处理失败')
            return f" {error}"
    except requests.Timeout:
        return " 预处理超时，请检查视频文件或稍后重试"
    except Exception as e:
        return f" 预处理出错: {str(e)}"


def start_training(dataset_name, project_name, gpu_id):
    """开始训练"""
    if not dataset_name:
        return "请先上传并预处理视频", 0
    
    if not project_name:
        project_name = dataset_name
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/train",
            json={
                'dataset_name': dataset_name,
                'project_name': project_name,
                'gpu_id': int(gpu_id) if gpu_id else 0
            },
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            global current_task_id
            current_task_id = data.get('task_id')
            return f" 训练任务已启动 (ID: {current_task_id})\n\n提示: 点击下方'刷新训练状态'按钮查看进度", 0
        else:
            error = response.json().get('error', '训练启动失败')
            return f" {error}", 0
    except Exception as e:
        return f" 启动训练出错: {str(e)}", 0


def get_training_status():
    """获取训练状态"""
    global current_task_id
    if not current_task_id:
        return "未开始训练", 0
    
    try:
        response = requests.get(f"{API_BASE_URL}/train/status/{current_task_id}", timeout=5)
        if response.status_code == 200:
            data = response.json()
            status = data.get('status', 'unknown')
            progress = data.get('progress', 0)
            message = data.get('message', '')
            stage = data.get('stage', '')
            
            status_text = f"状态: {status}"
            if stage:
                status_text += f" | 阶段: {stage}"
            if message:
                status_text += f"\n{message}"
            
            return status_text, progress
        else:
            return "无法获取训练状态", 0
    except Exception as e:
        return f"获取状态出错: {str(e)}", 0


def refresh_models():
    """刷新模型列表"""
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            
            trained_models = [m['name'] for m in models if m.get('trained')]
            
            if trained_models:
                choices = ['-- 选择模型 --'] + trained_models
                return gr.update(choices=choices), f" 找到 {len(trained_models)} 个已训练模型"
            else:
                return gr.update(choices=['-- 选择模型 --']), " 暂无已训练的模型"
        else:
            return gr.update(), " 获取模型列表失败"
    except Exception as e:
        return gr.update(), f" 获取模型列表出错: {str(e)}"


def start_inference(model_name, audio_file):
    """开始推理"""
    if not model_name or model_name == '-- 选择模型 --':
        return None, "请先选择模型"
    
    try:
        body = {
            'dataset_name': model_name,
            'project_name': model_name,
            'use_train': False
        }
        
        # 如果有音频文件，先处理
        if audio_file is not None:
            # 上传音频文件
            audio_path = audio_file.name if hasattr(audio_file, 'name') else str(audio_file)
            try:
                with open(audio_path, 'rb') as f:
                    files = {'file': f}
                    data = {'extractor': 'deepspeech'}
                    upload_response = requests.post(
                        f"{API_BASE_URL}/audio/process",
                        files=files,
                        data=data,
                        timeout=300
                    )
                    
                    if upload_response.status_code == 200:
                        upload_data = upload_response.json()
                        if upload_data.get('feature_file'):
                            body['audio_file'] = upload_data['feature_file']
            except Exception as e:
                return None, f" 音频处理失败: {str(e)}"
        
        # 开始推理
        response = requests.post(
            f"{API_BASE_URL}/inference",
            json=body,
            timeout=1800
        )
        
        if response.status_code == 200:
            data = response.json()
            video_url = data.get('video_url')
            if video_url:
                # 构建完整URL
                base_url = API_BASE_URL.replace('/api', '')
                if not video_url.startswith('http'):
                    full_url = f"{base_url}{video_url}"
                else:
                    full_url = video_url
                return full_url, " 推理完成！"
            else:
                return None, data.get('message', '推理完成但未找到视频')
        else:
            error = response.json().get('error', '推理失败')
            return None, f" {error}"
    except requests.Timeout:
        return None, " 推理超时（超过30分钟）"
    except Exception as e:
        return None, f" 推理出错: {str(e)}"


def chat_with_model(model_name, message, history):
    """与模型对话"""
    if not model_name or model_name == '-- 选择模型 --':
        return history, "请先选择模型"
    
    if not message:
        return history, ""
    
    # 添加用户消息
    history.append([message, None])
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={
                'message': message,
                'dataset_name': model_name,
                'project_name': model_name
            },
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            bot_response = data.get('response', '抱歉，我无法理解。')
            history[-1][1] = bot_response
            return history, ""
        else:
            error = response.json().get('error', '发送失败')
            history[-1][1] = f"错误: {error}"
            return history, ""
    except Exception as e:
        history[-1][1] = f"错误: {str(e)}"
        return history, ""


def evaluate_videos(pred_video, truth_video, metrics_list):
    """评估视频指标"""
    if pred_video is None or truth_video is None:
        return "请上传预测视频和真实视频", {}
    
    try:
        # 准备文件
        pred_path = pred_video.name if hasattr(pred_video, 'name') else str(pred_video)
        truth_path = truth_video.name if hasattr(truth_video, 'name') else str(truth_video)
        
        # 构建指标字符串
        metrics_str = ','.join(metrics_list) if metrics_list else 'niqe,psnr,ssim,fid,lse_c,lse_d'
        
        # 上传文件并评估
        with open(pred_path, 'rb') as pf, open(truth_path, 'rb') as tf:
            files = {
                'pred_video': pf,
                'truth_video': tf
            }
            data = {'metrics': metrics_str}
            
            response = requests.post(
                f"{API_BASE_URL}/evaluate",
                files=files,
                data=data,
                timeout=3600  # 评估可能需要较长时间
            )
        
        if response.status_code == 200:
            data = response.json()
            results = data.get('results', {})
            
            # 格式化结果
            result_text = "评估结果:\n" + "="*40 + "\n"
            for metric, value in results.items():
                result_text += f"{metric}: {value:.6f}\n"
            result_text += "="*40
            
            return result_text, results
        else:
            error = response.json().get('error', '评估失败')
            return f" {error}", {}
    except Exception as e:
        return f" 评估出错: {str(e)}", {}


# 创建Gradio界面
with gr.Blocks(title="DEGSTalk - 智能对话人脸合成", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 🎬 DEGSTalk - 智能对话人脸合成系统
    
    基于3D Gaussian Splatting的说话人脸生成系统
    """)
    
    # 健康检查
    with gr.Row():
        health_status = gr.Textbox(
            label="系统状态",
            value=check_api_health(),
            interactive=False
        )
        refresh_health_btn = gr.Button(" 刷新状态", size="sm")
    
    refresh_health_btn.click(
        fn=lambda: check_api_health(),
        outputs=health_status
    )
    
    # 标签页
    with gr.Tabs() as tabs:
        # ========== 模型训练标签页 ==========
        with gr.Tab(" 模型训练"):
            gr.Markdown("### 训练自己的说话人脸模型")
            
            with gr.Row():
                with gr.Column(scale=1):
                    train_video = gr.File(
                        label="上传训练视频",
                        file_types=["video"]
                    )
                    train_dataset_name = gr.Textbox(
                        label="数据集名称",
                        placeholder="自动从文件名获取",
                        interactive=False
                    )
                    train_upload_btn = gr.Button(" 上传视频", variant="primary")
                    train_upload_status = gr.Textbox(label="上传状态", interactive=False)
                
                with gr.Column(scale=1):
                    train_project_name = gr.Textbox(
                        label="项目名称",
                        placeholder="输入项目名称（默认使用数据集名称）"
                    )
                    train_gpu_id = gr.Number(
                        label="GPU ID",
                        value=0,
                        precision=0,
                        minimum=0
                    )
                    train_preprocess_btn = gr.Button(" 预处理视频", variant="secondary")
                    train_start_btn = gr.Button(" 开始训练", variant="primary")
            
            train_preprocess_status = gr.Textbox(label="预处理状态", interactive=False)
            
            train_status = gr.Textbox(
                label="训练状态",
                value="未开始训练",
                interactive=False,
                lines=4
            )
            
            train_progress_bar = gr.Slider(
                label="训练进度 (%)",
                minimum=0,
                maximum=100,
                value=0,
                interactive=False
            )
            
            train_refresh_btn = gr.Button(" 刷新训练状态", variant="secondary")
            
            # 训练相关事件
            train_upload_btn.click(
                fn=upload_video,
                inputs=train_video,
                outputs=[train_dataset_name, train_upload_status]
            )
            
            train_preprocess_btn.click(
                fn=preprocess_video,
                inputs=train_dataset_name,
                outputs=train_preprocess_status
            )
            
            train_start_btn.click(
                fn=start_training,
                inputs=[train_dataset_name, train_project_name, train_gpu_id],
                outputs=[train_status, train_progress_bar]
            )
            
            train_refresh_btn.click(
                fn=get_training_status,
                outputs=[train_status, train_progress_bar]
            )
        
        # ========== 视频推理标签页 ==========
        with gr.Tab(" 视频推理"):
            gr.Markdown("### 使用训练好的模型生成说话视频")
            
            with gr.Row():
                with gr.Column(scale=1):
                    inference_model = gr.Dropdown(
                        label="选择模型",
                        choices=["-- 选择模型 --"],
                        value="-- 选择模型 --"
                    )
                    inference_refresh_btn = gr.Button(" 刷新模型列表", size="sm")
                    inference_model_status = gr.Textbox(label="模型状态", interactive=False)
                
                with gr.Column(scale=1):
                    inference_audio = gr.File(
                        label="上传音频文件（可选）",
                        file_types=["audio"]
                    )
                    inference_btn = gr.Button("🎬 开始推理", variant="primary", size="lg")
            
            inference_status = gr.Textbox(label="推理状态", interactive=False)
            inference_video = gr.Video(label="生成的视频")
            
            # 推理相关事件
            inference_refresh_btn.click(
                fn=refresh_models,
                outputs=[inference_model, inference_model_status]
            )
            
            inference_btn.click(
                fn=start_inference,
                inputs=[inference_model, inference_audio],
                outputs=[inference_video, inference_status]
            )
        
        # ========== 实时对话标签页 ==========
        with gr.Tab("💬 实时对话"):
            gr.Markdown("### 与模型进行实时对话并生成视频")
            
            with gr.Row():
                with gr.Column(scale=1):
                    chat_model = gr.Dropdown(
                        label="选择对话模型",
                        choices=["-- 选择模型 --"],
                        value="-- 选择模型 --"
                    )
                    chat_refresh_btn = gr.Button(" 刷新模型列表", size="sm")
                
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="对话",
                        height=400,
                        show_label=False
                    )
                    chat_input = gr.Textbox(
                        label="输入消息",
                        placeholder="输入你的消息...",
                        show_label=False
                    )
                    chat_send_btn = gr.Button(" 发送", variant="primary")
            
            chat_status = gr.Textbox(label="状态", interactive=False, visible=False)
            
            # 对话相关事件
            chat_refresh_btn.click(
                fn=refresh_models,
                outputs=[chat_model, chat_status]
            )
            
            chat_send_btn.click(
                fn=chat_with_model,
                inputs=[chat_model, chat_input, chatbot],
                outputs=[chatbot, chat_input]
            )
            
            chat_input.submit(
                fn=chat_with_model,
                inputs=[chat_model, chat_input, chatbot],
                outputs=[chatbot, chat_input]
            )
        
        # ========== 评价指标标签页 ==========
        with gr.Tab(" 评价指标"):
            gr.Markdown("### 评估生成视频的质量指标")
            gr.Markdown("""
            支持的指标：
            - **NIQE**: Natural Image Quality Evaluator（自然图像质量评估）
            - **PSNR**: Peak Signal-to-Noise Ratio（峰值信噪比）
            - **SSIM**: Structural Similarity Index（结构相似性指数）
            - **FID**: Fréchet Inception Distance（Fréchet起始距离）
            - **LSE-C**: Lip Sync Error - Continuous（唇同步误差-连续）
            - **LSE-D**: Lip Sync Error - Discrete（唇同步误差-离散）
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    eval_pred_video = gr.File(
                        label="上传预测视频（生成的视频）",
                        file_types=["video"]
                    )
                    eval_truth_video = gr.File(
                        label="上传真实视频（参考视频）",
                        file_types=["video"]
                    )
                    
                    eval_metrics = gr.CheckboxGroup(
                        label="选择要计算的指标",
                        choices=[
                            ("NIQE", "niqe"),
                            ("PSNR", "psnr"),
                            ("SSIM", "ssim"),
                            ("FID", "fid"),
                            ("LSE-C", "lse_c"),
                            ("LSE-D", "lse_d")
                        ],
                        value=["niqe", "psnr", "ssim", "fid", "lse_c", "lse_d"]
                    )
                    
                    eval_btn = gr.Button(" 开始评估", variant="primary", size="lg")
                
                with gr.Column(scale=1):
                    eval_status = gr.Textbox(
                        label="评估状态",
                        value="等待评估...",
                        interactive=False,
                        lines=15
                    )
                    eval_results_json = gr.JSON(
                        label="评估结果（JSON）",
                        visible=True
                    )
            
            # 评估事件
            eval_btn.click(
                fn=evaluate_videos,
                inputs=[eval_pred_video, eval_truth_video, eval_metrics],
                outputs=[eval_status, eval_results_json]
            )
    
    # 页脚
    gr.Markdown("""
    ---
    **DEGSTalk** - Decomposed Per-Embedding Gaussian Fields for Hair-Preserving Talking Face Synthesis
    
     详细文档: 查看项目README文件
    """)

if __name__ == "__main__":
    # 启动Gradio应用
    try:
        print("=" * 50)
        print("DEGSTalk Gradio界面启动中...")
        print(f"API地址: {API_BASE_URL}")
        print("=" * 50)
        app.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            show_error=True
        )
    except Exception as e:
        print(f"\n启动Gradio失败: {e}")
        print("\n请尝试运行修复脚本:")
        print("  Windows: fix_gradio.bat")
        print("  Linux/Mac: ./fix_gradio.sh")
        import traceback
        traceback.print_exc()
        raise
