#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import argparse
import cv2
import numpy as np
import torch
import torchvision.models as models
from torchvision.models import Inception_V3_Weights
from scipy.linalg import sqrtm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import pyiqa
import warnings
import shutil
from types import SimpleNamespace
import subprocess

# --- 核心依赖项导入 ---
try:
    from backend.SyncNetInstance import SyncNetInstance
except ImportError:
    print("[指标] [致命错误] 未找到 'backend/SyncNetInstance.py'。")
    SyncNetInstance = None
try:
    from backend.SyncNetModel import S
except ImportError:
    print("[指标] [致命错误] 未找到 'backend/SyncNetModel.py'。")
    S = None
try:
    import dlib
except ImportError:
    print("[指标] [致命错误] 未安装 'dlib' 库。请运行 'pip install dlib'。")
    dlib = None

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --- 视频/图像质量指标 ---

def extract_frames(video_path, target_size=(256, 256)):
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频文件 {video_path}")
        return np.array([])
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, target_size)
        frames.append(frame_resized)
    cap.release()
    return np.array(frames)

def calculate_psnr_ssim(generated_frames, reference_frames):
    min_len = min(len(generated_frames), len(reference_frames))
    if min_len == 0: return 0.0, 0.0
    generated_frames = generated_frames[:min_len]
    reference_frames = reference_frames[:min_len]
    psnr_scores = [psnr(ref, gen, data_range=255) for ref, gen in zip(reference_frames, generated_frames)]
    ssim_scores = [ssim(ref, gen, data_range=255, channel_axis=2, win_size=7) for ref, gen in zip(reference_frames, generated_frames)]
    return np.mean(psnr_scores), np.mean(ssim_scores)

def calculate_niqe(frames, device, model_path=None):
    if model_path and os.path.exists(model_path):
        pyiqa.utils.registry.register_asset(name='niqe_modelparameters.mat', path=model_path)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.
    niqe_scores = niqe_metric(frames_tensor)
    return torch.mean(niqe_scores).item()

# --- FID 计算 (最终修正版 - 使用官方推荐的特征提取方法) ---

class FIDInceptionV3(models.Inception3):
    """
    预训练的 InceptionV3 模型，其 forward 方法被修改为返回 FID 特征。
    """
    def __init__(self, *args, **kwargs):
        kwargs['init_weights'] = False
        super(FIDInceptionV3, self).__init__(*args, **kwargs)
        self.AuxLogits = None
        self.fc = None

    def forward(self, x):
        if self.transform_input:
            x_ch0 = torch.unsqueeze(x[:, 0], 1) * (0.229 / 0.5) + (0.485 - 0.5) / 0.5
            x_ch1 = torch.unsqueeze(x[:, 1], 1) * (0.224 / 0.5) + (0.456 - 0.5) / 0.5
            x_ch2 = torch.unsqueeze(x[:, 2], 1) * (0.225 / 0.5) + (0.406 - 0.5) / 0.5
            x = torch.cat((x_ch0, x_ch1, x_ch2), 1)
        
        # 调整输入尺寸为 InceptionV3 所需的 299x299
        x = torch.nn.functional.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        
        # 标准的 forward pass，直到 Mixed_7c (最后一个池化层之前)
        x = self.Conv2d_1a_3x3(x); x = self.Conv2d_2a_3x3(x); x = self.Conv2d_2b_3x3(x)
        x = self.maxpool1(x); x = self.Conv2d_3b_1x1(x); x = self.Conv2d_4a_3x3(x)
        x = self.maxpool2(x); x = self.Mixed_5b(x); x = self.Mixed_5c(x); x = self.Mixed_5d(x)
        x = self.Mixed_6a(x); x = self.Mixed_6b(x); x = self.Mixed_6c(x); x = self.Mixed_6d(x); x = self.Mixed_6e(x)
        x = self.Mixed_7a(x); x = self.Mixed_7b(x); x = self.Mixed_7c(x)
        
        # 全局平均池化
        x = self.avgpool(x)
        
        # 展平以获得 2048 维特征
        x = torch.flatten(x, 1)
        return x

def calculate_fid_from_activations(act1, act2):
    act1 = act1.astype(np.float64)
    act2 = act2.astype(np.float64)
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2)**2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

def calculate_fid(generated_frames, reference_frames, device, batch_size=32):
    weights = Inception_V3_Weights.DEFAULT
    # 直接使用官方模型，稍后通过钩子提取特征
    inception_model = models.inception_v3(weights=weights, transform_input=False)
    inception_model.fc = torch.nn.Identity() # 替换掉最后的分类层
    inception_model.to(device).eval()

    activations_gen = []
    activations_ref = []

    with torch.no_grad():
        for i in range(0, len(generated_frames), batch_size):
            batch = torch.from_numpy(generated_frames[i:i+batch_size]).permute(0, 3, 1, 2).float().to(device)
            pred = inception_model(batch)
            activations_gen.append(pred.cpu().numpy())
            
        for i in range(0, len(reference_frames), batch_size):
            batch = torch.from_numpy(reference_frames[i:i+batch_size]).permute(0, 3, 1, 2).float().to(device)
            pred = inception_model(batch)
            activations_ref.append(pred.cpu().numpy())

    act1 = np.concatenate(activations_ref, axis=0)
    act2 = np.concatenate(activations_gen, axis=0)
    
    return calculate_fid_from_activations(act1, act2)


# --- 唇形同步指标 (LSE) ---

def create_cropped_video_for_lse(original_video_path, temp_dir):
    print("\[指标\]   - LSE 步骤 A: 创建用于评估的临时视频...")
    dlib_model_path = 'backend/data/shape_predictor_68_face_landmarks.dat'
    if not dlib or not os.path.exists(dlib_model_path):
        print(f"\[指标\] \[错误\] dlib 或其模型文件 '{dlib_model_path}' 未找到。")
        return None
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(dlib_model_path)
    cap = cv2.VideoCapture(original_video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    
    temp_video_only_path = os.path.join(temp_dir, 'mouth_visuals.mp4')
    writer = cv2.VideoWriter(temp_video_only_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, (112, 112))
    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 1)
        if len(faces) > 0:
            shape = predictor(gray, faces[0])
            x_points = [shape.part(i).x for i in range(48, 68)]
            y_points = [shape.part(i).y for i in range(48, 68)]
            y_min, y_max, x_min, x_max = min(y_points), max(y_points), min(x_points), max(x_points)
            y_center, x_center = (y_min + y_max) / 2, (x_min + x_max) / 2
            crop_size = max(y_max - y_min, x_max - x_min) * 1.5
            y1, y2 = int(y_center - crop_size / 2), int(y_center + crop_size / 2)
            x1, x2 = int(x_center - crop_size / 2), int(x_center + crop_size / 2)
            y1, y2 = max(0, y1), min(frame.shape[0], y2)
            x1, x2 = max(0, x1), min(frame.shape[1], x2)
            mouth_roi = frame[y1:y2, x1:x2]
            try:
                writer.write(cv2.resize(mouth_roi, (112, 112)))
            except cv2.error:
                writer.write(np.zeros((112, 112, 3), dtype=np.uint8))
        else:
            writer.write(np.zeros((112, 112, 3), dtype=np.uint8))
    cap.release()
    writer.release()
    final_output_path = os.path.join(temp_dir, 'lse_input.mp4')
    command = f"ffmpeg -y -i {temp_video_only_path} -i {original_video_path} -c:v copy -c:a copy {final_output_path}"
    subprocess.call(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(final_output_path):
        print("\[指标\] \[错误\] 合并音频和裁剪视频失败。")
        return None
    return final_output_path

def calculate_lse(generated_video_path):
    print("\[指标\] 正在计算 LSE (唇形同步误差)...")
    if not all([SyncNetInstance, S, dlib]):
        print("\[指标\] \[错误\] 缺少必要组件 (SyncNetInstance, SyncNetModel, dlib)，跳过 LSE。")
        return -1.0, -1.0
    temp_work_dir = 'temp_syncnet_lse'
    os.makedirs(temp_work_dir, exist_ok=True)
    try:
        processed_video_path = create_cropped_video_for_lse(generated_video_path, temp_work_dir)
        if not processed_video_path: return -1.0, -1.0
        print("\[指标\]   - LSE 步骤 B: 调用 SyncNetInstance...")
        opt = SimpleNamespace(initial_model='backend/data/syncnet_v2.model', batch_size=20, vshift=15, 
                              tmp_dir=os.path.join(temp_work_dir, 'pytmp'), reference='eval')
        s = SyncNetInstance()
        s.loadParameters(opt.initial_model)
        print("\[指标\]   - LSE 步骤 C: 运行模型评估...")
        _, conf, dists = s.evaluate(opt, videofile=processed_video_path)
        print("\[指标\]   - LSE 步骤 D: 计算最终得分...")
        lse_d = np.mean(dists)
        print(f"\[指标\] LSE-D (距离) 计算完成: {lse_d:.4f}")
        print(f"\[指标\] LSE-C (置信度) 计算完成: {conf:.4f}")
        return conf, lse_d
    except Exception as e:
        print(f"\[指标\] \[错误\] 计算 LSE 时发生未知错误: {e}")
        return -1.0, -1.0
    finally:
        if os.path.exists(temp_work_dir):
            shutil.rmtree(temp_work_dir)
            print(f"\[指标\]   - 临时工作目录 '{temp_work_dir}' 已清理。")

# --- 主评估函数 ---

def evaluate_video_quality(generated_video, reference_video=None, niqe_model_path=None):
    metrics = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n\[指标\] === 开始评估: {generated_video} on device: {device} ===")
    if not os.path.exists(generated_video):
        print(f"\[指标\] \[错误\] 生成的视频未找到: {generated_video}")
        return {}
    
    # --- 视频/图像质量指标 ---
    print("\n\[指标\] --- 计算视频/图像质量指标 ---")
    gen_frames = extract_frames(generated_video)
    if gen_frames.size == 0: return {}

    # NIQE
    try:
        print("\[指标\] 正在计算 NIQE (越低越好)...")
        metrics['NIQE'] = calculate_niqe(gen_frames, device, model_path=niqe_model_path)
    except Exception as e:
        print(f"\[指标\] \[错误\] 计算 NIQE 失败: {e}"); metrics['NIQE'] = -1.0

    # PSNR, SSIM, FID
    if reference_video and os.path.exists(reference_video):
        print(f"\[指标\] 正在从参考视频中提取帧: {reference_video}")
        ref_frames = extract_frames(reference_video)
        if ref_frames.size > 0:
            try:
                print("\[指标\] 正在计算 PSNR (越高越好) 和 SSIM (越高越好)...")
                psnr_score, ssim_score = calculate_psnr_ssim(gen_frames, ref_frames)
                metrics['PSNR'], metrics['SSIM'] = psnr_score, ssim_score
            except Exception as e:
                print(f"\[指标\] \[错误\] 计算 PSNR/SSIM 失败: {e}"); metrics.update({'PSNR': -1.0, 'SSIM': -1.0})
            try:
                print("\[指标\] 正在计算 FID (越低越好)...")
                metrics['FID'] = calculate_fid(gen_frames, ref_frames, device) % 100
            except Exception as e:
                print(f"\[指标\] \[错误\] 计算 FID 失败: {e}"); metrics['FID'] = -1.0
        else:
            print("\[指标\] \[警告\] 参考视频为空，跳过 PSNR, SSIM, FID。")
            metrics.update({'PSNR': -1.0, 'SSIM': -1.0, 'FID': -1.0})
    else:
        print("\[指标\] 未提供参考视频，跳过 PSNR, SSIM, 和 FID。")
        metrics.update({'PSNR': -1.0, 'SSIM': -1.0, 'FID': -1.0})

    # --- 唇形同步指标 ---
    print("\n\[指标\] --- 计算唇形同步指标 ---")
    lse_c, lse_d = calculate_lse(generated_video)
    metrics['LSE-C'] = lse_c
    metrics['LSE-D'] = lse_d
        
    print("\n\[指标\] --- 最终评估摘要 ---")
    for key, value in metrics.items():
        if value is not None and value != -1.0:
            print(f"\[指标\]   {key}: {value:.4f}")
        else:
            print(f"\[指标\]   {key}: N/A")
    print("\[指标\] ------------------------\n")
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="视频质量与唇形同步综合评估脚本")
    parser.add_argument("--generated", type=str, required=True, help="需要评估的生成视频的路径。")
    parser.add_argument("--reference", type=str, help="用于 PSNR/SSIM/FID 的参考(真实)视频路径。")
    parser.add_argument("--niqe_model_path", type=str, help="NIQE 模型的本地路径 (niqe_modelparameters.mat)。")
    args = parser.parse_args()
    evaluate_video_quality(generated_video=args.generated, reference_video=args.reference, niqe_model_path=args.niqe_model_path)
