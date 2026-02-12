# run.py

import argparse
import yaml
import os
import cv2
import numpy as np
from tqdm import tqdm

# 导入我们在 src 中封装好的模块
from src import DetectorFactory, TrackerFactory, TrajectoryAnalyzer
from src import parse_complex_gt_text, simulate_drops
from src.utils import evaluate_metrics, plot_analysis_curve, save_video_result

def main(args):
    # 1. 加载配置文件
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
        
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    # 1.1 准备统一的权重目录
    weights_dir = cfg.get('paths', {}).get('weights_dir', 'data/weights')
    os.makedirs(weights_dir, exist_ok=True)
    print(f"Weights will be stored in: {weights_dir}")

    # 1.2 自动读取视频 FPS
    video_path = cfg['data']['video_path']
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    tmp_cap = cv2.VideoCapture(video_path)
    video_fps = tmp_cap.get(cv2.CAP_PROP_FPS)
    tmp_cap.release()
    
    # 如果读取失败（有些视频损坏），给一个默认值 25
    if video_fps <= 0 or np.isnan(video_fps):
        print("[Warning] Could not read FPS automatically, defaulting to 25.")
        video_fps = 25
    else:
        print(f"[Auto-FPS] Detected video FPS: {video_fps:.2f}")

    # 1.3 将参数注入到子模块配置中
    # 注入 FPS 到 tracker 配置
    cfg['tracker']['fps'] = video_fps
    
    # 注入 权重绝对路径 到 detector 配置
    # 这里的逻辑是：如果 detector 里配的是文件名，就加上目录；如果是绝对路径就不动
    det_name = cfg['detector'].get('model_name', 'yolo11n.pt')
    if not os.path.isabs(det_name):
        cfg['detector']['model_path'] = os.path.join(weights_dir, det_name)
    else:
        cfg['detector']['model_path'] = det_name

    # 注入 ReID 权重路径 到 tracker 配置 (如果有的话)
    reid_name = cfg['tracker'].get('reid_weights_name', 'osnet_x0_25_msmt17.pt')
    cfg['tracker']['reid_weights_path'] = os.path.join(weights_dir, reid_name)    
    print(f"========== Running Experiment: {cfg['experiment_name']} ==========")
    print(f"Mode: {cfg['mode']}")
    
    # 准备路径
    video_path = cfg['data']['video_path']
    cache_dir = cfg['data'].get('cache_dir', 'data/cache')
    output_dir = os.path.join('runs', cfg['experiment_name'])
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    
    # 2. 检测阶段 (Detection)
    # 缓存文件名包含视频名和模型名，避免冲突
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    det_model = cfg['detector'].get('model_name', 'default')
    cache_name = f"{video_name}_{det_model}.npy"
    cache_path = os.path.join(cache_dir, cache_name)
    
    print("\n[Stage 1] Object Detection")
    detector = DetectorFactory.get_detector(cfg['detector'])
    # all_detections: List[np.array], 每个元素是当帧的检测框
    all_detections = detector.run(video_path, cache_path)
    
    # 3. 数据流准备 (Data Preparation)
    # 根据 mode 决定是“模拟丢帧”还是“读取真实丢帧”
    clip_start = cfg['data'].get('clip_start', 0)
    clip_end = cfg['data'].get('clip_end', len(all_detections))
    
    # 截取视频片段 (只处理 clip_start 到 clip_end 的帧)
    # 注意：all_detections 索引对应原始视频帧号
    clipped_detections = all_detections[clip_start:clip_end]
    
    if cfg['mode'] == 'synthetic':
        print(f"\n[Stage 2] Simulating Frame Drops (Rate: {cfg['simulation']['drop_rate']})")
        # 模拟丢帧：返回“稀疏”的检测流
        # stream_data: List[(original_frame_idx, boxes)]
        # gt_drops: Set(original_frame_idx) 被丢掉的帧
        stream_data, gt_drops_global = simulate_drops(
            clipped_detections, 
            drop_rate=cfg['simulation']['drop_rate'],
            seed=cfg['simulation'].get('seed', 42)
        )
        
        # 因为 simulate_drops 返回的是相对 clipped_detections 的索引，我们需要调整回全局或者相对实验的视角
        # 这里为了简单，我们认为 stream_data 中的 original_frame_idx 就是我们分析的时间轴
        gt_drops = gt_drops_global
        
    elif cfg['mode'] == 'real':
        print("\n[Stage 2] Loading Ground Truth from File")
        # 真实模式：不丢弃任何检测结果，按顺序处理
        stream_data = [(i, boxes) for i, boxes in enumerate(clipped_detections)]
        
        # 加载 GT
        with open(cfg['data']['gt_file'], 'r', encoding='utf-8') as f:
            gt_text = f.read()
            
        gt_drops = parse_complex_gt_text(
            gt_text, 
            clip_start=clip_start, 
            clip_end=clip_end
        )
    else:
        raise ValueError(f"Unknown mode: {cfg['mode']}")

    # 4. 跟踪阶段 (Tracking)
    print(f"\n[Stage 3] Multi-Object Tracking ({cfg['tracker']['type']})")
    tracker = TrackerFactory.get_tracker(cfg['tracker'])
    
    # 如果使用 BoxMOT，某些算法需要图像特征，需要读取视频
    need_image = True 
    cap = cv2.VideoCapture(video_path) 
    trajectories = {}  # {track_id: [(frame_idx, box), ...]}
    
    for i, (frame_idx, dets) in enumerate(tqdm(stream_data, desc="Tracking")):
        # frame_idx 是相对于 clip 片段的索引 (如果是 synthetic，中间会有跳跃)
        
        frame_img = None
        if need_image and cap:
            # 读取对应帧的图像
            # 注意：如果 video 文件很大，频繁 set(CV_CAP_PROP_POS_FRAMES) 会很慢
            # 优化：如果是顺序读取，最好不要跳跃。但在 synthetic 模式下，物理上的帧确实跳过了
            real_frame_pos = clip_start + frame_idx
            cap.set(cv2.CAP_PROP_POS_FRAMES, real_frame_pos)
            ret, frame_img = cap.read()
            if not ret: break
        
        # 更新跟踪器
        # 注意：这里传入的 img 可能是 None (如果算法不需要)
        # tracks: [x1, y1, x2, y2, id, conf, cls]
        tracks = tracker.update(dets, frame_img)
        
        # 记录轨迹
        for t in tracks:
            tid = int(t[4])
            box = t[:4]
            if tid not in trajectories:
                trajectories[tid] = []
            # 记录: (这一帧在实验序列中的索引, 框)
            # 在 synthetic 模式下，i 是连续的(0,1,2...)，而 frame_idx 是跳跃的(0,1,3...)
            # 分析器需要知道 frame_idx 才能算出“时间差”？
            # 不，分析器通常看的是“连续帧之间”的位移。
            # 如果我们想检测丢帧，我们应该记录 frame_idx (代表物理时间)。
            # 当 Analyzer 发现 frame_idx=1 和 frame_idx=3 的位置距离过大，它会报警。
            # *修正逻辑*：Analyzer 应该看 trajectories 的 frame_idx。
            trajectories[tid].append((frame_idx, box))
            
    if cap: cap.release()

    # 5. 分析阶段 (Analysis)
    print("\n[Stage 4] Motion Analysis")
    analyzer = TrajectoryAnalyzer(cfg['analysis'])
    
    # 结果包含: 预测的异常帧集合，以及用于画图的平均位移数据
    results = analyzer.detect_anomalies(trajectories)
    pred_anomalies = results['anomalies']
    
    # 6. 评估与可视化 (Evaluation)
    print("\n[Stage 5] Evaluation")
    
    # 计算指标
    # 注意：gt_drops 和 pred_anomalies 里的索引必须是对齐的
    metrics = evaluate_metrics(pred_anomalies, gt_drops)
    
    print("-" * 40)
    print(f"Ground Truth Drops: {len(gt_drops)}")
    print(f"Predicted Drops : {len(pred_anomalies)}")
    print("-" * 40)
    print(f"TP: {metrics['TP']}")
    print(f"FP: {metrics['FP']}")
    print(f"FN: {metrics['FN']}")
    print(f"Precision : {metrics['Precision']:.4f}")
    print(f"Recall    : {metrics['Recall']:.4f}")
    print(f"F1 Score  : {metrics['F1']:.4f}")
    print("-" * 40)
    
    # 保存结果到 log
    with open(os.path.join(output_dir, 'metrics.yaml'), 'w') as f:
        yaml.dump(metrics, f)
        
    # 绘制曲线图
    plot_analysis_curve(
        results['mean_shifts'], 
        pred_anomalies, 
        gt_drops, 
        save_path=os.path.join(output_dir, 'analysis_curve.png')
    )
    
    print(f"Results saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/demo.yaml', help='Path to config file')
    args = parser.parse_args()
    main(args)