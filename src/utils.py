# src/utils.py

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def get_color(idx):
    """根据ID生成固定颜色，保证同一个ID颜色不变"""
    idx = int(idx) * 3
    color = ((37 * idx) % 255, (17 * idx) % 255, (29 * idx) % 255)
    return color

def draw_tracks_on_frame(image, tracks):
    """
    在图像上绘制跟踪框和ID
    Args:
        image (np.array): BGR 图像
        tracks (list): 格式 [[x1, y1, x2, y2, id, ...], ...]
    Returns:
        np.array: 标注后的图像
    """
    annotated_img = image.copy()
    for t in tracks:
        # 不同的跟踪器返回格式长度可能不同，但前5位通常是 x1,y1,x2,y2,id
        if len(t) < 5: continue
        
        x1, y1, x2, y2 = map(int, t[:4])
        track_id = int(t[4])
        
        color = get_color(track_id)
        
        # 画框
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        
        # 画ID标签
        label = f"ID: {track_id}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(annotated_img, (x1, y1 - 20), (x1 + w, y1), color, -1)
        cv2.putText(annotated_img, label, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    
    return annotated_img

def evaluate_metrics(pred_set, gt_set, tolerance=1):
    """
    计算二分类指标 (增加容差匹配)
    Args:
        tolerance (int): 允许的误差范围。例如 1 表示前后差 1 帧也算对。
    """
    TP = 0
    # 为了防止重复匹配，使用副本
    gt_remaining = gt_set.copy()
    
    # 1. 计算 TP (匹配成功的)
    for pred in pred_set:
        match_found = False
        # 在 [pred-tol, pred+tol] 范围内找有没有真值
        for offset in range(-tolerance, tolerance + 1):
            target = pred + offset
            if target in gt_remaining:
                TP += 1
                gt_remaining.remove(target) # 一个真值只能被匹配一次
                match_found = True
                break
                
    # 2. 计算 FP (预测了但没对上的)
    FP = len(pred_set) - TP
    
    # 3. 计算 FN (真值里没被找出来的)
    FN = len(gt_set) - TP
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-16)
    
    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4)
    }

def plot_analysis_curve(mean_shifts, anomalies, gt_drops, save_path=None):
    """
    绘制位移曲线和检测结果，用于生成实验报告插图
    """
    plt.figure(figsize=(12, 6))
    
    # 1. 绘制基础位移曲线
    frames = list(range(len(mean_shifts)))
    plt.plot(frames, mean_shifts, label='Avg Motion Distance', color='dodgerblue', linewidth=1.5, alpha=0.8)
    
    # 2. 绘制 Ground Truth (绿色虚线)
    first_gt = True
    for gt in gt_drops:
        if gt < len(mean_shifts):
            plt.axvline(x=gt, color='limegreen', alpha=0.3, linestyle='--', 
                        label='Ground Truth' if first_gt else "")
            first_gt = False
            
    # 3. 绘制 预测异常点 (红色X)
    first_pred = True
    for pred in anomalies:
        if pred < len(mean_shifts):
            val = mean_shifts[pred]
            plt.scatter(pred, val, color='red', s=60, marker='x', zorder=5,
                        label='Detected Drop' if first_pred else "")
            first_pred = False
    
    plt.title("Traffic Motion Analysis & Frame Drop Detection")
    plt.xlabel("Frame Index")
    plt.ylabel("Pixel Displacement")
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Utils] Analysis plot saved to {save_path}")
    else:
        plt.show()
    plt.close()

def save_video_result(frames_dir, output_path, trajectories, start_frame=0, max_frames=None, fps=25):
    """
    (可选) 将跟踪结果保存为视频，方便人工核查
    """
    # 获取图片列表
    images = sorted([img for img in os.listdir(frames_dir) if img.endswith(".jpg")])
    if not images:
        return
        
    # 读取第一帧获取尺寸
    first_frame = cv2.imread(os.path.join(frames_dir, images[0]))
    h, w, _ = first_frame.shape
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    print(f"[Utils] Saving visualization video to {output_path}...")
    
    count = 0
    # 将 trajectory 转换为按帧索引的字典，方便快速查询
    # trajectories format: {track_id: [(frame_idx, box), ...]}
    # 需要转为: {frame_idx: [[box, id], ...]}
    frame_tracks = {}
    for tid, data in trajectories.items():
        for (f_idx, box) in data:
            if f_idx not in frame_tracks: frame_tracks[f_idx] = []
            frame_tracks[f_idx].append(list(box) + [tid])
            
    for i, img_name in enumerate(images):
        if i < start_frame: continue
        if max_frames and count >= max_frames: break
        
        img_path = os.path.join(frames_dir, img_name)
        frame = cv2.imread(img_path)
        
        # 获取当前帧的跟踪数据 (注意这里的 i 是原始视频的绝对帧号)
        # 如果是模拟丢帧实验，这里的 i 可能需要映射，这里简化处理假设 i 就是帧号
        current_tracks = frame_tracks.get(i, [])
        
        annotated = draw_tracks_on_frame(frame, current_tracks)
        out.write(annotated)
        count += 1
        
    out.release()
    print("[Utils] Video saved.")