# src/dataloader.py

import re
import numpy as np
import os

def parse_complex_gt_text(text_content, clip_start=0, clip_end=None):
    """
    解析复杂的真值文本（包含中文、范围和离散数字）。
    
    Args:
        text_content (str): Word文档转换来的原始文本内容。
        clip_start (int): 视频截取的起始帧号（因为你可能只跑前2000帧）。
        clip_end (int): 视频截取的结束帧号。
    
    Returns:
        set: 包含所有异常丢帧索引的集合（基于截取后的视频片段，从0开始计数）。
    """
    dropped_frames_global = set()
    
    # 1. 预处理：统一标点符号，去除换行
    # 将中文逗号、顿号、换行符都替换为英文逗号
    text = text_content.replace('，', ',').replace('、', ',').replace('\n', ',')
    
    # 2. 提取范围类型的数据 (例如 "5360至5369" 或 "13:47:41至13:47:45")
    # 注意：这里我们暂时忽略时间戳格式的范围，只处理帧号格式 "数字至数字"
    # 正则逻辑：匹配 "数字" + 空白 + "至" + 空白 + "数字"
    ranges = re.finditer(r'(\d+)\s*至\s*(\d+)', text)
    
    # 用一个列表记录已经匹配到的范围字符串，稍后将它们从文本中删除，避免重复匹配单个数字
    matched_ranges = []
    
    for match in ranges:
        start_frame = int(match.group(1))
        end_frame = int(match.group(2))
        
        # 简单校验：如果数字过大且不像帧号（像时间戳），可能需要额外过滤
        # 但根据你提供的文本，直接按帧号处理即可
        if start_frame < end_frame:
            for i in range(start_frame, end_frame + 1):
                dropped_frames_global.add(i)
        
        matched_ranges.append(match.group(0))

    # 3. 将已处理的范围文本剔除，只保留离散数字
    text_cleaned = text
    for r_str in matched_ranges:
        text_cleaned = text_cleaned.replace(r_str, ' ')

    # 4. 提取剩余的离散数字
    # \b 代表单词边界，避免把 "2023" 这种年份误读（虽然这里主要是帧号）
    singles = re.findall(r'\b\d+\b', text_cleaned)
    for num_str in singles:
        dropped_frames_global.add(int(num_str))

    # 5. 处理截取偏移 (Clipping & Offset)
    # 如果实验只跑 0~2000 帧，而真值里有 5000 帧的数据，需要过滤掉
    # 同时，如果 clip_start = 100，原本的第 105 帧在现在的视频里是第 5 帧
    
    final_gt = set()
    if clip_end is None:
        clip_end = float('inf')
        
    for global_idx in dropped_frames_global:
        if clip_start <= global_idx < clip_end:
            # 转换为相对于 clip_start 的索引
            relative_idx = global_idx - clip_start
            final_gt.add(relative_idx)
            
    print(f"[DataLoader] Parsed GT: Found {len(dropped_frames_global)} global drops.")
    print(f"[DataLoader] After clipping ({clip_start}-{clip_end}): {len(final_gt)} drops relevant to this experiment.")
    
    return final_gt


def simulate_drops(all_detections, drop_rate=0.1, seed=42):
    """
    对完整的检测结果进行降采样，模拟丢帧。
    
    Args:
        all_detections (list): 每一项是一个 np.array (检测框)，代表原始连续视频的每一帧。
        drop_rate (float): 丢帧比例，0.1 代表丢弃 10% 的帧。
        seed (int): 随机种子，保证实验可复现。
        
    Returns:
        tuple: (simulated_stream, ground_truth_drops)
            - simulated_stream: 一个列表，元素是 (original_frame_idx, boxes)。
                                被丢弃的帧不会出现在这里。
            - ground_truth_drops: 一个 set，包含被丢弃的帧号（相对于原始视频）。
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_frames = len(all_detections)
    # 保证首尾帧不丢，防止程序一开始就崩，或者计算越界
    if total_frames < 3:
        return [(i, all_detections[i]) for i in range(total_frames)], set()

    # 生成所有帧的索引
    all_indices = np.arange(total_frames)
    
    # 候选丢帧池：排除首尾
    candidates = all_indices[1:-1]
    
    # 随机选择要丢弃的帧
    num_drops = int(total_frames * drop_rate)
    dropped_indices = set(np.random.choice(candidates, size=num_drops, replace=False))
    
    # 构建模拟的数据流
    # 这是关键：Tracker 接收到的数据流将是不连续的
    simulated_stream = []
    
    for i in range(total_frames):
        if i not in dropped_indices:
            # 保留该帧：记录 (原始帧号, 检测框数据)
            simulated_stream.append((i, all_detections[i]))
            
    return simulated_stream, dropped_indices