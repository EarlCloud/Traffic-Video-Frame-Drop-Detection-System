# src/__init__.py

"""
Traffic Frame Drop Detection Package
初始化模块，统一暴露核心工厂类和工具函数。
"""

# 从各个子模块中导入核心类/函数
# 注意：在接下来的步骤中创建完 detector.py, tracker.py 等文件后，这些引用才会生效
# 如果现在的编辑器提示 "Module not found" 是正常的，写完后面几个文件就好了。

from .detector import DetectorFactory
from .tracker import TrackerFactory
from .analyzer import TrajectoryAnalyzer
from .dataloader import parse_complex_gt_text, simulate_drops

# 定义包的版本
__version__ = "1.0.0"

# 定义 import src 时暴露的内容
__all__ = [
    "DetectorFactory",
    "TrackerFactory", 
    "TrajectoryAnalyzer",
    "parse_complex_gt_text",
    "simulate_drops"
]