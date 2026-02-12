# Traffic Video Frame Drop Detection System

## Introduction

This project implements a computer vision-based system for detecting **frame drops** (temporal anomalies) in traffic surveillance videos. The system analyzes the micro-movement trajectories of vehicles to identify abnormal displacement mutations caused by video lag or frame loss, utilizing physical motion laws.

The system features a modular architecture integrating State-of-the-Art (SOTA) object detectors and Multi-Object Tracking (MOT) algorithms. It supports both synthetic simulation for stress testing and real-world evaluation with ground truth.

### Key Features

- **Multi-Model Support**:
  - **Detectors**: YOLOv8, YOLO11, RT-DETR, Faster-RCNN.
  - **Trackers**: DeepOCSORT, BoT-SORT, StrongSORT, ByteTrack, IoU Tracker.
- **Dual Evaluation Modes**:
  - **Synthetic Mode**: Automatically simulates frame drops by randomly removing frames from a continuous video to test algorithm sensitivity.
  - **Real Mode**: Supports evaluation on real-world surveillance videos with manual Ground Truth annotations.
- **Modular Architecture**: Designed with the Factory Pattern. Algorithm combinations can be switched instantly via YAML configuration files, making it ideal for **Ablation Studies**.

## Project Structure

**Note**: Due to data privacy regulations, the dataset used for experiments is **not included** in this repository. However, the `data/` directory structure is preserved below to guide you on how to organize your local files.

```
Traffic-Frame-Drop-Detection/
├── configs/                # Experiment configuration files (YAML)
│   ├── 01_baseline_real.yaml
│   ├── 02_yolo11m_deepocsort_real.yaml
│   └── ...
├── data/                   # Data directory (Create this locally)
│   ├── videos/             # Input video files (e.g., .mp4, .webm)
│   ├── gt/                 # Ground Truth annotation files (.txt)
│   └── weights/            # Model weights (YOLO, ReID models)
├── src/                    # Source code
│   ├── analyzer.py         # Motion analysis and anomaly detection core
│   ├── dataloader.py       # GT parsing and frame drop simulation
│   ├── detector.py         # Detector wrapper (Ultralytics/Torchvision)
│   ├── tracker.py          # Tracker wrapper (BoxMOT/IoU)
│   └── utils.py            # Visualization and evaluation utilities
├── runs/                   # Experiment outputs (logs, plots, videos)
├── run.py                  # Single experiment entry point
├── run_all.sh              # Batch experiment script (Linux)
└── requirements.txt        # Python dependencies
```

### Data Source

While the proprietary dataset is not provided, one of the videos used for experimental validation is publicly available on YouTube:

- **Source**: https://www.youtube.com/watch?v=MNn9qKG2UFI

You can download this video to `data/videos/` to replicate the experiments.

## Quick Start

### 1. Installation

It is recommended to use Conda to create a virtual environment:

```bash
conda create -n frame_drop python=3.10
conda activate frame_drop

# Install basic dependencies
pip install numpy opencv-python matplotlib scipy tqdm pyyaml ultralytics

# Install BoxMOT (Linux)
pip install boxmot --no-deps
pip install lapx cython-bbox

# Install BoxMOT (Windows)
# Ensure Visual Studio C++ Build Tools are installed
# pip install git+https://github.com/samson-wang/cython_bbox.git#egg=cython-bbox
# pip install boxmot --no-deps
```

### 2. Data Preparation

Since the `data` folder is excluded from the repository, please create the following directory structure locally:

1. Create a folder named `data` in the project root.
2. Inside `data`, create three subfolders: `videos`, `gt`, and `weights`.
3. Place your video files into `data/videos/`.
4. Download ReID weights (e.g., `osnet_x0_25_msmt17.pt`) and place them into `data/weights/`.

### 3. Running Experiments

**Run a Single Experiment**:

```bash
python run.py --config configs/02_yolo11m_deepocsort_real.yaml
```

**Run Batch Experiments (Linux)**:

```bash
chmod +x run_all.sh
./run_all.sh
```

## Benchmark

We evaluated different algorithm combinations in a real-world traffic surveillance scenario. The results demonstrate that **YOLO11m + DeepOCSORT** achieves the best balance between precision and recall.

| **Algorithm Combination** | **F1 Score** | **Precision** | **Recall** | **TP** | **FP** | **FN** |
| ------------------------- | ------------ | ------------- | ---------- | ------ | ------ | ------ |
| **YOLO11m + DeepOCSORT**  | **0.8169**   | **0.8529**    | **0.7838** | **29** | **5**  | **8**  |
| RT-DETR + BoT-SORT        | 0.7273       | 0.8276        | 0.6486     | 24     | 5      | 13     |
| YOLO11m + ByteTrack       | 0.6129       | 0.7600        | 0.5135     | 19     | 6      | 18     |
| YOLOv8n + StrongSORT      | 0.5909       | 0.5098        | 0.7027     | 26     | 25     | 11     |
| Faster-RCNN + IoU         | 0.5574       | 0.7083        | 0.4595     | 17     | 7      | 20     |

### Analysis

- **DeepOCSORT**: Thanks to its robust ReID integration and Observation-Centric recovery (OCR) mechanism, it effectively captures sudden displacement caused by frame drops without losing track IDs.
- **ByteTrack & BoT-SORT**: These algorithms exhibit overly aggressive Kalman Filter smoothing, which tends to mask the "jump" signals caused by frame drops, leading to lower recall.
- **Nano Models (YOLOv8n)**: The detection jitter from lightweight models results in a high False Positive (FP) rate, making them unsuitable for precise temporal anomaly detection.

### Visualization

The figure below illustrates the displacement curve analysis using DeepOCSORT. **Red crosses** indicate detected frame drops, while **green dashed lines** represent the Ground Truth.

<img src=".\demo.png" alt="demo" style="zoom:50%;" />

## Configuration

All experiment parameters are controlled via YAML files:

YAML

```yaml
detector:
  type: "ultralytics"     # or "torchvision"
  model_name: "yolo11m.pt"

tracker:
  type: "deepocsort"      # deepocsort, botsort, bytetrack, strongsort, iou
  reid_weights_name: "osnet_x0_25_msmt17.pt"

analysis:
  window_size: 7          # Sliding window size
  threshold_ratio: 1.5    # Anomaly threshold (Current > Avg * 1.5)
  min_objects: 1          # Minimum number of objects required for calculation
```

## References

This project leverages the following open-source libraries:

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [BoxMOT: SOTA Tracking Modules](https://github.com/mikel-brostrom/yolo_tracking)