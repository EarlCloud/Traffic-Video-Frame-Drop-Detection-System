# src/detector.py

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

class BaseDetector:
    """所有检测器的基类"""
    def run(self, video_path, cache_path):
        raise NotImplementedError

class UltralyticsDetector(BaseDetector):
    """
    封装 Ultralytics 库，支持 YOLOv8, YOLO11, RT-DETR 等模型。
    """
    def __init__(self, cfg):
        # cfg['model_name'] 例如: 'yolo11m.pt', 'rtdetr-l.pt'
        self.model_name = cfg.get('model_name', 'yolo_model')
        model_path = cfg.get('model_path', cfg.get('model_name'))
        if not os.path.exists(model_path) and not os.path.isabs(model_path):
             # 这是一个纯文件名（如 yolo11n.pt），YOLO 会自己处理
             target_model = model_path
        elif os.path.exists(model_path):
             # 文件确实存在，直接用
             target_model = model_path
        else:
             # 路径指向的文件不存在（例如 data/weights/yolo11n.pt 还没下载）
             # 策略：退回到仅使用 model_name，让 YOLO 库下载到默认位置（通常是根目录）
             # 提示用户手动移动文件
             print(f"[Detector] Warning: Weights not found at {model_path}.")
             print(f"[Detector] Fallback to model name '{cfg['model_name']}' to trigger download.")
             target_model = cfg['model_name'] 
        self.model_path = target_model
        print(f"[Detector] Loading YOLO model from: {self.model_path}")
        self.model = YOLO(target_model)
        self.conf = cfg.get('conf_thres', 0.5)
        self.device = cfg.get('device', 'cuda')
        
    def run(self, video_path, cache_path):
        # 1. 检查缓存是否存在
        if os.path.exists(cache_path):
            print(f"[Detector] Loading cached detections from {cache_path}")
            return np.load(cache_path, allow_pickle=True)
            
        print(f"[Detector] Running {self.model_name} inference on {video_path}...")
        
        # 2. 执行推理
        # stream=True 可以减少长视频的内存占用
        results = self.model(video_path, conf=self.conf, device=self.device, stream=True, verbose=False)
        
        all_dets = []
        # 使用 tqdm 显示进度条 (因为是 generator，需要手动包装)
        # 注意：stream模式下我们无法预知总帧数，所以 tqdm 可能不显示进度条长度
        for r in tqdm(results, desc="YOLO Inference"):
            # 提取检测框: [x1, y1, x2, y2, conf, cls]
            if r.boxes and len(r.boxes) > 0:
                # cpu() -> numpy()
                boxes = r.boxes.data.cpu().numpy()
            else:
                boxes = np.empty((0, 6))
            
            all_dets.append(boxes)
            
        # 3. 保存缓存
        # allow_pickle=True 是必须的，因为我们要存由 numpy array 组成的 list
        np.save(cache_path, np.array(all_dets, dtype=object))
        print(f"[Detector] Saved cache to {cache_path}")
        
        return all_dets

class TorchVisionDetector(BaseDetector):
    """
    封装 Torchvision 库，专门用于运行 Faster R-CNN 等经典模型。
    这部分代码展示了你处理底层 Tensor 和 PyTorch 模型的原生能力。
    """
    def __init__(self, cfg):
        self.device = torch.device(cfg.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
        self.conf = cfg.get('conf_thres', 0.5)
        
        print(f"[Detector] Loading Faster R-CNN (ResNet50 FPN)...")
        # 使用默认的预训练权重
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn(weights=weights).to(self.device)
        self.model.eval()
        
        # 获取官方推荐的预处理转换 (Normalize, Resize等)
        self.transforms = weights.transforms()

    def run(self, video_path, cache_path):
        if os.path.exists(cache_path):
            print(f"[Detector] Loading cached FasterRCNN detections from {cache_path}")
            return np.load(cache_path, allow_pickle=True)

        print("[Detector] Running Faster R-CNN inference. This is slow, please wait...")
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        all_dets = []
        
        with torch.no_grad():
            for _ in tqdm(range(total_frames), desc="Faster R-CNN Inference"):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 预处理：BGR -> RGB -> Tensor
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # permute: (H, W, C) -> (C, H, W)
                img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)
                
                # 应用预处理并增加 batch 维度
                img_input = self.transforms(img_tensor).unsqueeze(0).to(self.device)
                
                # 推理
                predictions = self.model(img_input)[0]
                
                # 后处理
                boxes = predictions['boxes'].cpu().numpy()
                scores = predictions['scores'].cpu().numpy()
                labels = predictions['labels'].cpu().numpy()
                
                # 过滤 COCO 类别：车辆相关
                # COCO id: 3=car, 4=motorcycle, 6=bus, 8=truck
                # 注意：Torchvision 的 label 索引可能与 standard COCO 略有不同，
                # 但通常 weights.meta["categories"] 可以查询。这里简化处理，只看分数。
                
                # 过滤置信度
                mask = scores > self.conf
                
                if mask.sum() > 0:
                    # 格式化为 [x1, y1, x2, y2, conf, cls] 以对齐 YOLO 格式
                    valid_boxes = boxes[mask]
                    valid_scores = scores[mask]
                    valid_labels = labels[mask]
                    
                    # np.column_stack 将数组按列合并
                    det = np.column_stack([valid_boxes, valid_scores, valid_labels])
                else:
                    det = np.empty((0, 6))
                    
                all_dets.append(det)
                
        cap.release()
        
        np.save(cache_path, np.array(all_dets, dtype=object))
        print(f"[Detector] Saved cache to {cache_path}")
        return all_dets

class DetectorFactory:
    @staticmethod
    def get_detector(cfg):
        det_type = cfg.get('type', 'ultralytics')
        
        if det_type == 'ultralytics':
            return UltralyticsDetector(cfg)
        elif det_type == 'torchvision':
            return TorchVisionDetector(cfg)
        else:
            raise ValueError(f"Unknown detector type: {det_type}")