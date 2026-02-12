# src/analyzer.py

import numpy as np
from collections import defaultdict

class TrajectoryAnalyzer:
    """
    轨迹分析器：负责计算运动特征并检测丢帧异常。
    """
    def __init__(self, cfg):
        # 滑动窗口大小 (k)
        self.window_size = cfg.get('window_size', 5)
        # 异常判定阈值 (当前位移 > 平均位移 * ratio)
        self.threshold_ratio = cfg.get('threshold_ratio', 2.0)
        # 最小参与计算的车辆数 (防止单车噪声)
        self.min_objects = cfg.get('min_objects', 3)
        
    def _compute_center(self, box):
        """计算 bbox 中心点 (x, y)"""
        x1, y1, x2, y2 = box
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    def detect_anomalies(self, trajectories):
        """
        执行完整的分析流程。
        
        Args:
            trajectories (dict): 
                格式: {track_id: [(frame_idx, [x1, y1, x2, y2, ...]), ...]}
                
        Returns:
            dict: {
                "anomalies": set(frame_indices),  # 检测到的异常帧号
                "mean_shifts": list(float),       # 每一帧的平均位移数值 (用于画图)
                "frames": list(int)               # 对应的帧号列表 (用于画图x轴)
            }
        """
        print("[Analyzer] Starting motion analysis...")
        
        # 1. 重组数据：按帧索引组织 -> {frame_idx: {track_id: center_point}}
        centers_per_frame = defaultdict(dict)
        for tid, track_data in trajectories.items():
            for frame_idx, item in track_data:
                # item 可能是 [x1, y1, x2, y2, id, conf, cls] 或 [x1, y1, x2, y2]
                box = item[:4]
                centers_per_frame[frame_idx][tid] = self._compute_center(box)

        # 2. 排序帧号 (确保时间顺序)
        sorted_frames = sorted(centers_per_frame.keys())
        if len(sorted_frames) < 2:
            print("[Analyzer] Not enough frames to analyze.")
            return {"anomalies": set(), "mean_shifts": [], "frames": []}

        mean_shifts = []
        valid_frames = [] # 记录实际计算了位移的帧 (通常是第2帧开始)

        # 3. 计算帧间平均位移 (Global Mean Shift)
        for i in range(1, len(sorted_frames)):
            f_prev = sorted_frames[i-1]
            f_curr = sorted_frames[i]
            
            prev_objs = centers_per_frame[f_prev]
            curr_objs = centers_per_frame[f_curr]
            
            # 找共同存在的 ID (Tracking Success)
            common_ids = set(prev_objs.keys()) & set(curr_objs.keys())
            
            # 如果共同目标太少，数据不可靠，跳过或记为0
            if len(common_ids) < self.min_objects:
                # 这种情况下通常意味着大面积丢失目标（本身可能就是丢帧导致的）
                # 为了简化，这里暂时记录为上一次的值或0
                current_shift = 0.0
            else:
                # 计算所有共同车辆的位移
                shifts = []
                for tid in common_ids:
                    dist = np.linalg.norm(curr_objs[tid] - prev_objs[tid])
                    shifts.append(dist)
                
                current_shift = np.mean(shifts)
            
            mean_shifts.append(current_shift)
            valid_frames.append(f_curr)

        # 4. 滑动窗口检测异常 (Sliding Window Anomaly Detection)
        detected_anomalies = set()
        k = self.window_size
        
        print(f"[Analyzer] Analyzing {len(mean_shifts)} frame transitions...")

        for i in range(k, len(mean_shifts) - k):
            current_val = mean_shifts[i]
            current_frame = valid_frames[i]
            
            # 取前后 k 帧作为参考背景 (排除当前帧 i)
            neighbors = mean_shifts[i-k : i] + mean_shifts[i+1 : i+k+1]
            local_avg = np.mean(neighbors) if neighbors else 0
            
            # 避免除以零
            if local_avg < 1e-3: 
                continue
                
            # 判定逻辑：
            # 如果当前位移 是 周围平均位移 的 N 倍 -> 判定为丢帧 (Jump)
            # 或者 绝对差值超过比例 (参考你Notebook里的 abs(diff) > alpha * avg)
            
            # 这里使用倍率法，更适合检测 "突增" (丢帧通常导致位移变大)
            # 如果你需要检测 "卡顿/重复帧" (位移变小)，可以使用 abs 差值
            
            # 逻辑 A: 倍率法 (针对丢帧)
            if current_val > local_avg * self.threshold_ratio:
                print(f"  -> Frame {current_frame}: Shift {current_val:.2f} > {self.threshold_ratio}x Avg ({local_avg:.2f}) [ANOMALY]")
                detected_anomalies.add(current_frame)
            
            # 逻辑 B: 你的 Notebook 里的 alpha 方法 (包含突变大和突变小)
            # diff = abs(current_val - local_avg)
            # if diff > self.threshold_ratio * local_avg: ...
            
        print(f"[Analyzer] Detection finished. Found {len(detected_anomalies)} anomalies.")
        
        return {
            "anomalies": detected_anomalies,
            "mean_shifts": mean_shifts,
            "frames": valid_frames
        }