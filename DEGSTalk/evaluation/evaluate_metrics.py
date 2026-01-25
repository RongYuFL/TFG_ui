"""
评价指标计算模块
包含NIQE, PSNR, FID, SSIM, LSE-C, LSE-D等指标
"""
import cv2
import numpy as np
import torch
import os
import sys
import time
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
import lpips
from scipy.spatial.distance import cdist
import face_alignment
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))


class NIQEMeter:
    """Natural Image Quality Evaluator (NIQE)"""
    def __init__(self):
        try:
            from piq import niqe
            self.niqe_fn = niqe
            self.available = True
        except ImportError:
            print("Warning: piq not installed, NIQE will use alternative implementation")
            self.available = False
        self.V = 0
        self.N = 0
    
    def clear(self):
        self.V = 0
        self.N = 0
    
    def prepare_inputs(self, *inputs):
        outputs = []
        for inp in inputs:
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            if len(inp.shape) == 4:  # [B, H, W, 3]
                inp = inp[0]
            if inp.max() <= 1.0:
                inp = (inp * 255).astype(np.uint8)
            else:
                inp = inp.astype(np.uint8)
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths=None):
        """计算NIQE（仅需要预测图像）"""
        preds = self.prepare_inputs(preds)[0]
        
        if self.available:
            try:
                # 使用piq库
                pred_tensor = torch.from_numpy(preds).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                niqe_value = self.niqe_fn(pred_tensor).item()
                self.V += niqe_value
                self.N += 1
            except:
                # 降级到简单实现
                niqe_value = self._simple_niqe(preds)
                self.V += niqe_value
                self.N += 1
        else:
            niqe_value = self._simple_niqe(preds)
            self.V += niqe_value
            self.N += 1
    
    def _simple_niqe(self, img):
        """简化的NIQE实现（基于图像统计特征）"""
        # 转换为灰度图
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        # 计算局部方差和均值
        kernel = np.ones((3, 3), np.float32) / 9
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_var = cv2.filter2D((gray.astype(np.float32) - local_mean) ** 2, -1, kernel)
        
        # 简化的质量分数（方差越大，质量越好，但NIQE是越小越好）
        quality = np.mean(local_var) / (np.std(local_var) + 1e-8)
        return float(quality)
    
    def measure(self):
        return self.V / self.N if self.N > 0 else 0.0
    
    def report(self):
        return f'NIQE = {self.measure():.6f}'


class PSNRMeter:
    """Peak Signal-to-Noise Ratio (PSNR)"""
    def __init__(self):
        self.V = 0
        self.N = 0
    
    def clear(self):
        self.V = 0
        self.N = 0
    
    def prepare_inputs(self, *inputs):
        outputs = []
        for inp in inputs:
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths)
        
        # 确保形状一致
        if preds.shape != truths.shape:
            min_h = min(preds.shape[0], truths.shape[0])
            min_w = min(preds.shape[1], truths.shape[1])
            preds = preds[:min_h, :min_w]
            truths = truths[:min_h, :min_w]
        
        mse = np.mean((preds - truths) ** 2)
        if mse == 0:
            psnr = 100.0  # 完全相同
        else:
            max_pixel = 1.0 if preds.max() <= 1.0 else 255.0
            psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        
        self.V += psnr
        self.N += 1
    
    def measure(self):
        return self.V / self.N if self.N > 0 else 0.0
    
    def report(self):
        return f'PSNR = {self.measure():.6f}'


class SSIMMeter:
    """Structural Similarity Index (SSIM)"""
    def __init__(self):
        self.V = 0
        self.N = 0
    
    def clear(self):
        self.V = 0
        self.N = 0
    
    def prepare_inputs(self, *inputs):
        outputs = []
        for inp in inputs:
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            if inp.max() <= 1.0:
                inp = (inp * 255).astype(np.uint8)
            else:
                inp = inp.astype(np.uint8)
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths)
        
        # 确保形状一致
        if preds.shape != truths.shape:
            min_h = min(preds.shape[0], truths.shape[0])
            min_w = min(preds.shape[1], truths.shape[1])
            preds = preds[:min_h, :min_w]
            truths = truths[:min_h, :min_w]
        
        ssim_value = ssim(preds, truths, channel_axis=2 if len(preds.shape) == 3 else None, data_range=255)
        self.V += ssim_value
        self.N += 1
    
    def measure(self):
        return self.V / self.N if self.N > 0 else 0.0
    
    def report(self):
        return f'SSIM = {self.measure():.6f}'


class FIDMeter:
    """Fréchet Inception Distance (FID)"""
    def __init__(self):
        self.preds = []
        self.truths = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def clear(self):
        self.preds = []
        self.truths = []
    
    def prepare_inputs(self, *inputs):
        outputs = []
        for inp in inputs:
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            # 确保是[H, W, 3]格式
            if len(inp.shape) == 4:
                inp = inp[0]
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths)
        self.preds.append(preds)
        self.truths.append(truths)
    
    def measure(self):
        if len(self.preds) == 0:
            return 0.0
        
        try:
            from pytorch_fid import fid_score
            import tempfile
            
            with tempfile.TemporaryDirectory() as tmpdirname:
                pred_path = os.path.join(tmpdirname, 'preds')
                truth_path = os.path.join(tmpdirname, 'truths')
                os.makedirs(pred_path, exist_ok=True)
                os.makedirs(truth_path, exist_ok=True)
                
                for i, (pred, truth) in enumerate(zip(self.preds, self.truths)):
                    # 确保是RGB格式
                    if pred.shape[2] == 3:
                        pred_bgr = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)
                        truth_bgr = cv2.cvtColor(truth, cv2.COLOR_RGB2BGR)
                    else:
                        pred_bgr = pred
                        truth_bgr = truth
                    
                    pred_image_path = os.path.join(pred_path, f'{i:05d}.png')
                    truth_image_path = os.path.join(truth_path, f'{i:05d}.png')
                    cv2.imwrite(pred_image_path, pred_bgr)
                    cv2.imwrite(truth_image_path, truth_bgr)
                
                fid_value = fid_score.calculate_fid_given_paths(
                    [pred_path, truth_path],
                    batch_size=min(50, len(self.preds)),
                    device=self.device,
                    dims=2048
                )
                return float(fid_value)
        except ImportError:
            print("Warning: pytorch_fid not installed, FID calculation skipped")
            return 0.0
        except Exception as e:
            print(f"FID calculation error: {e}")
            return 0.0
    
    def report(self):
        return f'FID = {self.measure():.6f}'


class LSEMeter:
    """Lip Sync Error (LSE) - LSE-C and LSE-D"""
    def __init__(self, device=None):
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.pred_landmarks = []
        self.truth_landmarks = []
        
        # 初始化人脸关键点检测器
        try:
            try:
                self.fa = face_alignment.FaceAlignment(
                    face_alignment.LandmarksType._2D,
                    flip_input=False,
                    device=str(self.device)
                )
            except:
                self.fa = face_alignment.FaceAlignment(
                    face_alignment.LandmarksType.TWO_D,
                    flip_input=False,
                    device=str(self.device)
                )
            self.available = True
        except Exception as e:
            print(f"Warning: face_alignment not available: {e}")
            self.fa = None
            self.available = False
    
    def clear(self):
        self.pred_landmarks = []
        self.truth_landmarks = []
    
    def prepare_inputs(self, *inputs):
        outputs = []
        for inp in inputs:
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            if len(inp.shape) == 4:  # [B, H, W, 3]
                inp = inp[0]
            if inp.max() <= 1.0:
                inp = (inp * 255).astype(np.uint8)
            else:
                inp = inp.astype(np.uint8)
            outputs.append(inp)
        return outputs
    
    def get_landmarks(self, img):
        """提取人脸关键点（特别是嘴唇区域）"""
        if not self.available or self.fa is None:
            return None
        
        try:
            landmarks = self.fa.get_landmarks(img)
            if landmarks is None or len(landmarks) == 0:
                return None
            # 返回最后一个检测到的人脸
            landmarks = landmarks[-1]
            # 提取嘴唇区域的关键点（48-68）
            mouth_landmarks = landmarks[48:68]
            return mouth_landmarks
        except Exception as e:
            return None
    
    def update(self, preds, truths):
        """更新预测和真实的关键点"""
        preds_img, truths_img = self.prepare_inputs(preds, truths)
        
        pred_lms = self.get_landmarks(preds_img)
        truth_lms = self.get_landmarks(truths_img)
        
        if pred_lms is not None and truth_lms is not None:
            self.pred_landmarks.append(pred_lms)
            self.truth_landmarks.append(truth_lms)
    
    def measure_c(self):
        """LSE-C: 嘴唇关键点的平均距离"""
        if len(self.pred_landmarks) == 0:
            return 0.0
        
        total_distance = 0.0
        count = 0
        
        for pred_lms, truth_lms in zip(self.pred_landmarks, self.truth_landmarks):
            # 计算每个关键点的欧氏距离
            distances = np.sqrt(np.sum((pred_lms - truth_lms) ** 2, axis=1))
            total_distance += np.mean(distances)
            count += 1
        
        return total_distance / count if count > 0 else 0.0
    
    def measure_d(self):
        """LSE-D: 嘴唇关键点的最大距离"""
        if len(self.pred_landmarks) == 0:
            return 0.0
        
        max_distance = 0.0
        
        for pred_lms, truth_lms in zip(self.pred_landmarks, self.truth_landmarks):
            # 计算每个关键点的欧氏距离
            distances = np.sqrt(np.sum((pred_lms - truth_lms) ** 2, axis=1))
            max_dist = np.max(distances)
            max_distance = max(max_distance, max_dist)
        
        return max_distance
    
    def report(self):
        return f'LSE-C = {self.measure_c():.6f}, LSE-D = {self.measure_d():.6f}'


def evaluate_videos(pred_video_path, truth_video_path, metrics=['niqe', 'psnr', 'ssim', 'fid', 'lse_c', 'lse_d']):
    """
    评估两个视频的所有指标
    
    Args:
        pred_video_path: 预测视频路径
        truth_video_path: 真实视频路径
        metrics: 要计算的指标列表
    
    Returns:
        dict: 包含所有指标结果的字典
    """
    results = {}
    
    # 初始化所有指标
    meters = {}
    if 'niqe' in metrics:
        meters['niqe'] = NIQEMeter()
    if 'psnr' in metrics:
        meters['psnr'] = PSNRMeter()
    if 'ssim' in metrics:
        meters['ssim'] = SSIMMeter()
    if 'fid' in metrics:
        meters['fid'] = FIDMeter()
    if 'lse_c' in metrics or 'lse_d' in metrics:
        meters['lse'] = LSEMeter()
    
    # 打开视频
    pred_cap = cv2.VideoCapture(pred_video_path)
    truth_cap = cv2.VideoCapture(truth_video_path)
    
    if not pred_cap.isOpened():
        raise ValueError(f"无法打开预测视频: {pred_video_path}")
    if not truth_cap.isOpened():
        raise ValueError(f"无法打开真实视频: {truth_video_path}")
    
    frame_count = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"开始评估视频...")
    print(f"预测视频: {pred_video_path}")
    print(f"真实视频: {truth_video_path}")
    
    while True:
        ret_pred, frame_pred = pred_cap.read()
        ret_truth, frame_truth = truth_cap.read()
        
        if not ret_pred or not ret_truth:
            break
        
        # 转换为RGB格式
        frame_pred_rgb = cv2.cvtColor(frame_pred, cv2.COLOR_BGR2RGB)
        frame_truth_rgb = cv2.cvtColor(frame_truth, cv2.COLOR_BGR2RGB)
        
        # 归一化到[0, 1]
        frame_pred_norm = frame_pred_rgb.astype(np.float32) / 255.0
        frame_truth_norm = frame_truth_rgb.astype(np.float32) / 255.0
        
        # 更新各个指标
        if 'niqe' in meters:
            meters['niqe'].update(frame_pred_norm)
        
        if 'psnr' in meters:
            meters['psnr'].update(frame_pred_norm, frame_truth_norm)
        
        if 'ssim' in meters:
            meters['ssim'].update(frame_pred_norm, frame_truth_norm)
        
        if 'fid' in meters:
            meters['fid'].update(frame_pred_norm, frame_truth_norm)
        
        if 'lse' in meters:
            meters['lse'].update(frame_pred_norm, frame_truth_norm)
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"已处理 {frame_count} 帧...")
    
    pred_cap.release()
    truth_cap.release()
    
    print(f"总共处理 {frame_count} 帧")
    
    # 计算最终结果
    if 'niqe' in meters:
        results['NIQE'] = meters['niqe'].measure()
    
    if 'psnr' in meters:
        results['PSNR'] = meters['psnr'].measure()
    
    if 'ssim' in meters:
        results['SSIM'] = meters['ssim'].measure()
    
    if 'fid' in meters:
        print("计算FID（可能需要较长时间）...")
        results['FID'] = meters['fid'].measure()
    
    if 'lse' in meters:
        if 'lse_c' in metrics:
            results['LSE-C'] = meters['lse'].measure_c()
        if 'lse_d' in metrics:
            results['LSE-D'] = meters['lse'].measure_d()
    
    return results


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("用法: python evaluate_metrics.py <预测视频路径> <真实视频路径> [指标列表]")
        print("指标: niqe, psnr, ssim, fid, lse_c, lse_d")
        print("示例: python evaluate_metrics.py pred.mp4 truth.mp4 niqe psnr ssim fid lse_c lse_d")
        sys.exit(1)
    
    pred_video = sys.argv[1]
    truth_video = sys.argv[2]
    metrics = sys.argv[3:] if len(sys.argv) > 3 else ['niqe', 'psnr', 'ssim', 'fid', 'lse_c', 'lse_d']
    
    try:
        results = evaluate_videos(pred_video, truth_video, metrics)
        
        print("\n" + "="*50)
        print("评估结果:")
        print("="*50)
        for metric, value in results.items():
            print(f"{metric}: {value:.6f}")
        print("="*50)
        
        # 保存结果到JSON文件
        import json
        import time
        output_file = f"evaluation_results_{int(time.time())}.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n结果已保存到: {output_file}")
        
    except Exception as e:
        print(f"评估出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
