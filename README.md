#  VisionTrack AI — Real-Time Object Detection & Tracking Platform

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-13.0-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Ultralytics](https://img.shields.io/badge/YOLOv8-8.4.215-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade Computer Vision application engineered for high-throughput, low-latency **Object Detection** and **Temporal Multi-Object Tracking** (MOT). Built for the **CodeAlpha Artificial Intelligence Internship** (November 10 – December 10, 2026).

---

##  Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Hardware & Acceleration](#-hardware--acceleration)
- [Technology Stack](#-technology-stack)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Environment Setup](#-installation--environment-setup)
- [How to Run the Application](#-how-to-run-the-application)
- [Automated Testing](#-automated-testing)
- [Core Computer Vision Concepts](#-core-computer-vision-concepts)
- [Technical Interview Q&A](#-technical-interview-qa)
- [Future Enhancements](#-future-enhancements)
- [Author & Acknowledgments](#-author--acknowledgments)

---

##  Project Overview

Autonomous systems, robotics, smart cities, and surveillance pipelines require robust visual perception to not only identify objects within an isolated scene, but also maintain persistent identities across sequential video frames despite occlusions, dynamic camera motions, and varying scale.

**VisionTrack AI** combines **Ultralytics YOLOv8** convolutional backbones with **ByteTrack** association algorithms to deliver:
1. Multi-class object localization and boundary estimation at over 60+ FPS on laptop GPUs.
2. Two-stage bipartite matching that eliminates ID switching and recovers tracklets during partial or full occlusions.
3. GPU acceleration utilizing Tensor Cores with FP16 half-precision arithmetic.
4. An interactive, dark-themed operations dashboard with real-time telemetry.

---

##  Key Features

- **High-Throughput Image Detection:**
  - Detects up to 80 COCO categories simultaneously (pedestrians, vehicles, animals, sports equipment, etc.).
  - Configurable confidence thresholds ($0.05 \le \tau \le 1.00$) and Non-Maximum Suppression IoU thresholds.
  - Interactive table displaying detected classes, probabilities, coordinates, and one-click annotated image export.
- **Persistent Video Tracking (ByteTrack):**
  - Assigns unique integer Track IDs across consecutive frames.
  - Retains trajectory history trails visualising motion paths.
  - Computes cumulative unique object counts without duplicate tallying.
  - Exports processed MP4 videos directly to disk with integrated download capabilities.
- **Live Real-Time Webcam Stream:**
  - Real-time video processing pipeline supporting standard USB/integrated webcams.
  - Live FPS and per-frame latency monitoring HUD.
  - Graceful fallback and error reporting for unavailable camera ports.
- **Hardware Telemetry & Memory Safety:**
  - Real-time detection of CUDA runtime, device count, and VRAM utilization.
  - Auto-detection tuned for 6GB RTX 3050 Laptop GPUs to prevent Out-Of-Memory (OOM) crashes.
  - Seamless automatic fallback to host CPU if CUDA hardware is absent.

---

##  System Architecture

```text
                  Input Stream (Image, Video, Webcam)
                                   │
                                   ▼
        ┌────────────────────────────────────────────────────────┐
        │  1. Ingestion & Preprocessing (OpenCV / PIL)           │
        │     - Format conversion (BGR <-> RGB)                  │
        │     - Aspect-preserving Letterbox Resize (640x640)     │
        │     - FP16 Tensor Casting & CUDA Device Transfer       │
        └────────────────────────────────────────────────────────┘
                                   │
                                   ▼
        ┌────────────────────────────────────────────────────────┐
        │  2. YOLOv8 Deep Feature Extraction & Anchor-Free Head  │
        │     - Backbone: Modified CSPDarknet53 with C2f blocks  │
        │     - Neck: Path Aggregation Network (PAN-FPN)         │
        │     - Head: Decoupled Classification & Regression      │
        └────────────────────────────────────────────────────────┘
                                   │
                                   ▼
        ┌────────────────────────────────────────────────────────┐
        │  3. Non-Maximum Suppression (NMS) Filtering            │
        │     - Discards redundant overlapping bounding boxes    │
        │     - Threshold: Intersection over Union (IoU >= 0.45) │
        └────────────────────────────────────────────────────────┘
                                   │
                                   ▼
        ┌────────────────────────────────────────────────────────┐
        │  4. ByteTrack Multi-Object Tracking Engine             │
        │     - Stage 1: Associate High-Confidence Detections    │
        │     - Stage 2: Associate Low-Confidence Detections     │
        │     - Kalman Filter 8D State Estimation:               │
        │       [x_center, y_center, aspect_ratio, height, ...]  │
        │     - Linear Assignment via Jonker-Volgenant (lapx)    │
        └────────────────────────────────────────────────────────┘
                                   │
                                   ▼
        ┌────────────────────────────────────────────────────────┐
        │  5. Streamlit Reactive UI & KPI Analytics Engine       │
        │     - Real-Time Bounding Box & Trajectory Rendering    │
        │     - Rolling Average FPS & Latency Measurement        │
        │     - Pandas Categorical Aggregations & CSV/Media DL   │
        └────────────────────────────────────────────────────────┘
```

---

##  Hardware & Acceleration

The application is tuned to leverage modern NVIDIA RTX architectures:
- **Primary Target GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere Architecture, Compute 8.6).
- **Inference Runtime:** PyTorch `2.14.1+cu130` with CUDA 13.0.
- **Mixed Precision:** FP16 Tensor Core arithmetic is enabled by default to reduce memory bandwidth demands by 50% and double theoretical compute throughput.
- **VRAM Safeguards:** Dynamic memory caching and cleanup routines ensure memory remains within safe operational boundaries.

---

##  Technology Stack

| Component | Library / Framework | Version | Purpose |
|---|---|---|---|
| Language | **Python** | 3.13.7 | Core application programming language |
| Deep Learning | **PyTorch (CUDA)** | 2.14.1+cu130 | Tensor acceleration, CUDA runtime interface |
| Vision Backbone | **Ultralytics YOLO** | 8.4.215 | Single-stage anchor-free object detector |
| Tracking Engine | **ByteTrack / lapx** | 0.13.1 | Kalman filtering & linear assignment problem solver |
| Computer Vision | **OpenCV** | 5.1.0 | Video I/O, frame manipulation, drawing primitives |
| Web Dashboard | **Streamlit** | 1.67.0 | Reactive user interface & parameter sliders |
| Data Processing | **NumPy / Pandas** | 2.5.4 / 3.1.1 | Matrix math, statistical summarization |
| Testing | **Pytest** | 9.2.0 | Automated unit & integration verification |

---

##  Project Directory Structure

```text
CodeAlpha_Object_Detection/
├── config/
│   ├── __init__.py             # Config package exports
│   └── settings.py             # Global constants, hyperparameter defaults, model paths
├── core/
│   ├── __init__.py             # Vision package exports
│   ├── detector.py             # ObjectDetector class with YOLO model inference & box rendering
│   ├── tracker.py              # ObjectTracker class wrapping ByteTrack with persistent IDs
│   └── video_processor.py      # VideoProcessor pipeline for disk files and live webcam
├── utils/
│   ├── __init__.py             # Utilities package exports
│   ├── gpu_utils.py            # GPUManager class (CUDA inspection, VRAM queries, cleanup)
│   ├── metrics.py              # PerformanceTracker (rolling FPS) & DetectionStatistics
│   └── file_utils.py           # FileHandler (image decoding, video properties, safe I/O)
├── assets/
│   └── styles.css              # Custom dark-theme CSS dashboard aesthetics
├── models/
│   ├── .gitkeep                # Git tracking placeholder
│   └── yolov8n.pt              # YOLOv8 Nano weights (~6.2 MB)
├── outputs/
│   └── .gitkeep                # Processed images and exported videos
├── tests/
│   ├── test_detector.py        # Detector & Tracker integration tests
│   └── test_gpu.py             # CUDA hardware & memory unit tests
├── docs/
│   └── PROJECT_DOCUMENTATION.md# In-depth technical theory & mathematical documentation
├── app.py                      # Main Streamlit Dashboard Entrypoint
├── requirements.txt            # Dependency configuration
├── README.md                   # Comprehensive project documentation
└── .gitignore                  # Git exclusions for checkpoints, venvs, and videos
```

---

##  Installation & Environment Setup

### 1. Clone / Navigate to Project Directory
```powershell
cd CodeAlpha_Object_Detection
```

### 2. Activate Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .\venv\Scripts\activate.bat
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

##  How to Run the Application

Launch the Streamlit interactive dashboard with:

```powershell
streamlit run app.py
```

Streamlit will print the local server URL (e.g. `http://localhost:8501`). Open this URL in any browser to access:
- ** Dashboard & Diagnostics:** Live GPU memory stats, compute capability, and pipeline architecture.
- ** Image Detection:** Upload any photo to detect objects and inspect coordinates.
- ** Video Tracking:** Upload recorded footage to track entities across time with persistent IDs.
- ** Live Webcam:** Stream from camera index 0 with real-time FPS overlay.

---

##  Automated Testing

A comprehensive test suite is located in `tests/` covering model initialization, GPU hardware verification, synthetic inference, ByteTrack linear assignment, and file utilities.

Execute the test suite using:

```powershell
pytest tests -v
```

**Verified Test Results:**
```text
tests/test_detector.py::TestObjectDetector::test_model_initialization PASSED      [ 10%]
tests/test_detector.py::TestObjectDetector::test_detect_synthetic_image PASSED    [ 20%]
tests/test_detector.py::TestObjectDetector::test_invalid_image_input PASSED       [ 30%]
tests/test_detector.py::TestObjectTracker::test_tracker_initialization PASSED    [ 40%]
tests/test_detector.py::TestObjectTracker::test_track_consecutive_frames PASSED  [ 50%]
tests/test_detector.py::TestObjectTracker::test_tracker_reset PASSED              [ 60%]
tests/test_detector.py::TestFileUtils::test_extension_validation PASSED          [ 70%]
tests/test_gpu.py::test_cuda_hardware_detection PASSED                          [ 80%]
tests/test_gpu.py::test_device_selection PASSED                                 [ 90%]
tests/test_gpu.py::test_vram_cache_cleanup PASSED                               [100%]

============================= 10 passed in 14.49s =============================
```

---

##  Core Computer Vision Concepts

For comprehensive mathematical proofs and architectural equations, consult [`docs/PROJECT_DOCUMENTATION.md`](file:///c:/Users/mohamed_nor/OneDrive/Desktop/CodeAlpha-AI-Internship/CodeAlpha_Object_Detection/docs/PROJECT_DOCUMENTATION.md).

### 1. Object Detection vs. Object Tracking
- **Object Detection:** An **independent frame-level task**. Given an image, the model outputs bounding box coordinates $(x_1, y_1, x_2, y_2)$, a class label, and a confidence score. It has zero temporal memory.
- **Multi-Object Tracking (MOT):** A **sequential spatiotemporal task**. Given detections across video frames, the tracker determines correspondence over time, assigning consistent global Track IDs ($\text{ID}_1, \text{ID}_2, \dots$) and handling trajectory continuation through occlusions.

### 2. Intersection over Union (IoU)
IoU measures the spatial overlap between two bounding boxes $A$ and $B$:
$$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)}$$
Used during Non-Maximum Suppression (NMS) to eliminate duplicate detections and in ByteTrack to match predicted Kalman trajectories to detected boxes.

### 3. Non-Maximum Suppression (NMS)
YOLO predicts multiple overlapping candidate bounding boxes around the same physical object. NMS iteratively selects the candidate with the highest confidence score, adds it to the final output list, and deletes all remaining boxes whose $\text{IoU}$ with the selected box exceeds the specified threshold ($\text{IoU} \ge 0.45$).

### 4. ByteTrack: Two-Stage Association
Traditional tracking algorithms (e.g. SORT, DeepSORT) discard low-confidence detections ($conf < 0.5$) before association. When an object is partially occluded (such as a pedestrian walking behind a tree or lamp post), its confidence score drops sharply (e.g. to $0.25$), causing traditional trackers to drop the track and initiate a new ID once it reappears.

**ByteTrack solves this using a two-tier matching strategy:**
1. **Tier 1 Matching:** Matches high-confidence detections ($conf \ge 0.5$) to existing Kalman tracklets using IoU cost matrices solved by the Hungarian algorithm.
2. **Tier 2 Matching:** Takes the *unmatched* Kalman tracklets and attempts to associate them with the *low-confidence* detections ($0.1 \le conf < 0.5$). This recovers occluded or motion-blurred objects without introducing background false positives.

---

##  Technical Interview Q&A

### Q1: Why is YOLOv8 called an "Anchor-Free" detector?
**Answer:** Prior architectures (YOLOv3, YOLOv4, YOLOv5) utilized pre-defined anchor boxes of fixed aspect ratios calculated via k-means clustering on the training set. YOLOv8 abandons anchor boxes; instead, it directly predicts the distance from the center point of a grid cell to the top, bottom, left, and right boundaries $(l, r, t, b)$ using Distribution Focal Loss (DFL). This eliminates tedious hyperparameter tuning for anchor sizes and improves generalization on objects with unusual dimensions.

### Q2: What is the primary bottleneck in real-time video tracking pipelines?
**Answer:** The primary bottlenecks are:
1. **Host-to-Device Memory Bandwidth:** Copying high-resolution uncompressed video frames across the PCIe bus from host CPU RAM to GPU VRAM.
2. **Video Decoding / Encoding Overhead:** OpenCV's software-based H.264/MP4 encoding operates on the CPU, which can bottleneck high-speed GPU inference. Offloading decode/encode to NVIDIA NVDEC/NVENC hardware engines resolves this.

### Q3: How does FP16 Half-Precision boost inference speed on the RTX 3050?
**Answer:** NVIDIA RTX GPUs feature specialized hardware units called **Tensor Cores**. Standard FP32 floating-point values require 32 bits of storage and arithmetic pipeline width. FP16 uses 16 bits (1 sign bit, 5 exponent bits, 10 mantissa bits). Because each weight occupies half the memory bandwidth, cache hit rates improve, memory transfer times halve, and Tensor Cores can execute matrix multiply-accumulate operations at up to $2\times$ the clock throughput with negligible loss in mAP.

---

##  Future Enhancements

1. **Hardware-Accelerated Codecs:** Integrate NVIDIA DALI or PyAV for GPU-direct hardware decoding (NVDEC) and encoding (NVENC).
2. **Re-Identification (ReID) Features:** Pair ByteTrack with appearance embeddings (e.g., OSNet) to handle long-term re-identification when targets exit the frame for extended periods.
3. **Polygon Segmentation:** Upgrade from bounding boxes to pixel-level instance masks using YOLOv8-Seg models.
4. **Edge Deployment:** Export the model to NVIDIA TensorRT engine format (`.engine`) with INT8 quantization for sub-5ms latency on Jetson and embedded robotics platforms.

---

##  Author & Acknowledgments

- **Intern:** Mohamed Nor
- **Program:** CodeAlpha Artificial Intelligence Internship
- **Project Track:** Object Detection and Tracking
- **Supervisor / Evaluator:** CodeAlpha Internship Review Team
