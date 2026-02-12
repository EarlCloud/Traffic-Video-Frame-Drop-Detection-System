# src/tracker.py

import os # 补一个 import，防止 reid path 报错
import numpy as np
from scipy.optimize import linear_sum_assignment

# 尝试导入 boxmot，如果环境里没装也不影响运行 IoUTracker
try:
    # BoxMOT v10+ 版本类名变了，这里做一下兼容映射
    from boxmot import DeepOcSort as DeepOCSORT
    from boxmot import StrongSort as StrongSORT
    from boxmot import BotSort as BoTSORT
    from boxmot import ByteTrack
    
    BOXMOT_AVAILABLE = True
    print(f"[Tracker] BoxMOT loaded successfully!")
except ImportError as e:
    BOXMOT_AVAILABLE = False
    print(f"[Tracker] BoxMOT import failed: {e}")

class BaseTracker:
    def update(self, dets, img=None):
        """
        Args:
            dets (np.array): [x1, y1, x2, y2, conf, cls]
            img (np.array): 当前帧图像 (某些算法如DeepSORT需要提取特征)
        Returns:
            np.array: [x1, y1, x2, y2, id, conf, cls]
        """
        raise NotImplementedError

class IoUTracker(BaseTracker):
    """
    [Baseline] 简单的基于 IoU 的多目标跟踪器。
    
    原理：
    假设帧率较高，物体移动不快。
    直接计算上一帧轨迹框与当前帧检测框的 IoU 重叠度。
    利用匈牙利算法(linear_sum_assignment)进行最优匹配。
    不使用卡尔曼滤波，不使用外观特征。
    """
    def __init__(self, cfg):
        self.sigma_iou = cfg.get('iou_threshold', 0.5)  # 匹配阈值
        self.max_lost = cfg.get('max_lost', 5)          # 允许丢失几帧
        self.next_id = 1
        
        # 内部状态: 字典 {track_id: {'box': [x1,y1,x2,y2], 'lost': 0, 'conf': float, 'cls': int}}
        self.tracks = {} 

    def _calculate_iou_matrix(self, bboxes1, bboxes2):
        """计算两个框列表的 IoU 矩阵"""
        x11, y11, x21, y21 = np.split(bboxes1[:, :4], 4, axis=1)
        x12, y12, x22, y22 = np.split(bboxes2[:, :4], 4, axis=1)
        
        # 计算交集
        xx1 = np.maximum(x11, x12.T)
        yy1 = np.maximum(y11, y12.T)
        xx2 = np.minimum(x21, x22.T)
        yy2 = np.minimum(y21, y22.T)
        w = np.maximum(0., xx2 - xx1)
        h = np.maximum(0., yy2 - yy1)
        wh = w * h
        
        # 计算并集
        area1 = (x21 - x11) * (y21 - y11)
        area2 = (x22 - x12) * (y22 - y12)
        iou = wh / (area1 + area2.T - wh)
        return iou

    def update(self, dets, img=None):
        # 1. 预处理检测框
        if len(dets) == 0:
            # 如果这帧没检测到东西，所有现有轨迹 lost + 1
            delete_ids = []
            for tid in self.tracks:
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.max_lost:
                    delete_ids.append(tid)
            for tid in delete_ids:
                del self.tracks[tid]
            return np.empty((0, 7))

        updated_tracks = []
        
        # 获取当前活跃的轨迹
        track_ids = list(self.tracks.keys())
        if len(track_ids) > 0:
            track_boxes = np.array([self.tracks[tid]['box'] for tid in track_ids])
            det_boxes = dets[:, :4]
            
            # 2. 计算 IoU 矩阵 (Rows: Tracks, Cols: Detections)
            iou_matrix = self._calculate_iou_matrix(track_boxes, det_boxes)
            
            # 3. 匈牙利算法匹配 (使用负 IoU 求最小成本 = 最大 IoU)
            # row_indices: tracks索引, col_indices: detections索引
            row_indices, col_indices = linear_sum_assignment(-iou_matrix)
            
            unmatched_tracks = set(range(len(track_ids)))
            unmatched_dets = set(range(len(dets)))
            
            # 处理匹配成功的
            for r, c in zip(row_indices, col_indices):
                if iou_matrix[r, c] >= self.sigma_iou:
                    tid = track_ids[r]
                    # 更新轨迹：重置 lost 计数，更新坐标
                    self.tracks[tid]['box'] = det_boxes[c]
                    self.tracks[tid]['lost'] = 0
                    self.tracks[tid]['conf'] = dets[c][4]
                    self.tracks[tid]['cls'] = dets[c][5]
                    
                    unmatched_tracks.remove(r)
                    unmatched_dets.remove(c)
                    
                    # 添加到输出列表
                    updated_tracks.append(list(self.tracks[tid]['box']) + 
                                          [tid, self.tracks[tid]['conf'], self.tracks[tid]['cls']])
                else:
                    # IoU 太小，视为匹配失败
                    pass
            
            # 处理未匹配的轨迹 (Lost)
            for r in unmatched_tracks:
                tid = track_ids[r]
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] > self.max_lost:
                    del self.tracks[tid]
            
            # 处理未匹配的检测 (New Tracks)
            for c in unmatched_dets:
                self._init_track(dets[c])
                # 新轨迹如果在当前帧刚初始化，一般也输出
                tid = self.next_id - 1
                updated_tracks.append(list(self.tracks[tid]['box']) + 
                                      [tid, self.tracks[tid]['conf'], self.tracks[tid]['cls']])
                                      
        else:
            # 如果当前没有活跃轨迹，所有检测都初始化为新轨迹
            for d in dets:
                self._init_track(d)
                tid = self.next_id - 1
                updated_tracks.append(list(self.tracks[tid]['box']) + 
                                      [tid, self.tracks[tid]['conf'], self.tracks[tid]['cls']])

        return np.array(updated_tracks)

    def _init_track(self, det):
        self.tracks[self.next_id] = {
            'box': det[:4],
            'lost': 0,
            'conf': det[4],
            'cls': det[5]
        }
        self.next_id += 1


class BoxMOTWrapper(BaseTracker):
    """
    封装 BoxMOT 库中的高级跟踪器 (ByteTrack, DeepSORT, BoT-SORT 等)。
    """
    def __init__(self, cfg):
        if not BOXMOT_AVAILABLE:
            raise ImportError("BoxMOT is not installed. Please install it or use IoUTracker.")
            
        algo = cfg['type']  # bytetrack, botsort, deepocsort
        fps = cfg.get('fps', 30)
        reid_weights = cfg.get('reid_weights_path', 'data/weights/osnet_x0_25_msmt17.pt') 
        # 实例化 BoxMOT 跟踪器
        # 这里使用 Path 来指定 ReID 模型权重 (如果是 DeepSORT/BoT-SORT 需要)
        # 如果是 ByteTrack 则不需要 reid_weights
        print(f"[Tracker] Algo: {algo}, FPS: {fps:.2f}, ReID: {reid_weights}") 
        if algo == 'bytetrack':
            self.tracker = ByteTrack(fps=fps)
        elif algo == 'botsort':
            self.tracker = BoTSORT(
                reid_weights=reid_weights,  # 参数名改为 reid_weights
                device=0, 
                half=True,                  # 参数名改为 half
                fps=fps
            )
        elif algo == 'deepocsort':
            self.tracker = DeepOCSORT(
                reid_weights=reid_weights,  # 参数名改为 reid_weights
                device=0, 
                half=True,                  # 参数名改为 half
                fps=fps
            )
        elif algo == 'strongsort':
            self.tracker = StrongSORT(
                reid_weights=reid_weights,  # 参数名改为 reid_weights
                device=0, 
                half=True,                  # 参数名改为 half
                fps=fps
            )
        else:
            raise ValueError(f"Unknown BoxMOT tracker: {algo}")
            
    def update(self, dets, img):
        if len(dets) == 0:
            # BoxMOT 需要空的二维数组输入
            return np.empty((0, 7))
        
        # BoxMOT update 接口: detections (xyxy, conf, cls), image
        # BoxMOT 期望输入 numpy array
        
        # 注意：BoxMOT 的 update 可能会改变 dets 的顺序或过滤掉某些框
        # 返回格式: [x1, y1, x2, y2, id, conf, cls]
        tracks = self.tracker.update(dets, img)
        return tracks

class TrackerFactory:
    @staticmethod
    def get_tracker(cfg):
        t_type = cfg.get('type', 'iou')
        
        if t_type == 'iou':
            print(f"[Tracker] Initializing Baseline IoU Tracker (Sigma={cfg.get('iou_threshold', 0.5)})")
            return IoUTracker(cfg)
        elif t_type in ['bytetrack', 'botsort', 'deepocsort', 'strongsort']:
            print(f"[Tracker] Initializing BoxMOT Tracker: {t_type}")
            return BoxMOTWrapper(cfg)
        else:
            raise ValueError(f"Unknown tracker type: {t_type}")
