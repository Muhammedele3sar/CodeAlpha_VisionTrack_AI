# 👁️ VisionTrack AI
### Real-Time Object Detection and Tracking System

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**VisionTrack AI** is an AI-powered object detection and tracking application developed as part of the **CodeAlpha Artificial Intelligence Internship**.

The project combines YOLOv8 object detection, computer vision processing, and multi-object tracking to identify objects in visual input and maintain their tracking identities across video frames.

It provides an interactive Streamlit interface for working with image, video, and camera-based detection workflows supported by the application.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Detection and Tracking Pipeline](#-detection-and-tracking-pipeline)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [GPU and CUDA Support](#-gpu-and-cuda-support)
- [Testing and Validation](#-testing-and-validation)
- [Technical Concepts](#-technical-concepts)
- [Technical Interview Q&A](#-technical-interview-qa)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🌟 Project Overview

Object detection is a core computer vision task that enables machines to identify and locate objects in images and video streams.

However, detecting objects independently in each frame does not provide consistent identities over time.

VisionTrack AI combines object detection with tracking to provide a more complete visual analysis workflow.

The application uses:

- **YOLOv8** for object detection.
- **OpenCV** for image and video processing.
- **ByteTrack** for multi-object tracking.
- **PyTorch** as the deep learning framework.
- **Streamlit** for the interactive application interface.

The system is designed to process visual input, detect objects, associate detections across frames, and display the resulting tracking information.

---

## ✨ Key Features

### AI-Powered Object Detection

- YOLOv8-based object detection.
- Bounding-box visualization.
- Object class identification.
- Confidence-score display.
- Configurable detection settings where supported.

### Multi-Object Tracking

- Integration with ByteTrack.
- Object identity association across video frames.
- Tracking ID visualization.
- Tracking information maintained during video processing.

### Multiple Input Sources

- Image-based detection.
- Video-file processing.
- Camera-based input where supported by the configured environment.

### Interactive Application

- Streamlit dashboard.
- Detection and tracking controls.
- Visual output presentation.
- Custom CSS styling.
- Organized processing workflow.

### GPU Acceleration

- PyTorch-based inference.
- CUDA support when a compatible NVIDIA GPU environment is available.
- CPU execution as an alternative when GPU acceleration is unavailable.

---

## ⚙️ Detection and Tracking Pipeline

VisionTrack AI follows a computer vision pipeline that combines object detection and tracking.

```text
             Input Source
          Image / Video / Camera
                    |
                    v
             Frame Extraction
                    |
                    v
            Image Preprocessing
                    |
                    v
             YOLOv8 Detector
                    |
                    v
          Object Detection Results
          - Bounding Boxes
          - Class Labels
          - Confidence Scores
                    |
                    v
             ByteTrack Tracker
                    |
                    v
           Object ID Association
                    |
                    v
          Visualization and Output
                    |
                    v
              Streamlit UI
```

### Processing Workflow

1. The user selects an available input source.
2. The application loads the visual input.
3. Video sources are processed frame by frame.
4. YOLOv8 identifies objects in each frame.
5. Detection results are passed to the tracking component.
6. ByteTrack associates detections across frames.
7. Bounding boxes, labels, and tracking IDs are visualized.
8. The processed output is presented through the application.

---

## 🏛️ System Architecture

The project separates detection, tracking, video processing, configuration, and presentation into dedicated modules.

| Component | Responsibility |
|---|---|
| `app.py` | Streamlit interface and application workflow |
| `core/detector.py` | YOLOv8 model loading and object detection |
| `core/tracker.py` | Multi-object tracking functionality |
| `core/video_processor.py` | Video frame processing and output handling |
| `config.py` | Application and detection configuration |
| `assets/styles.css` | Custom interface styling |
| `utils/` | Supporting utility functions |
| `tests/` | Automated and validation tests |

This modular architecture separates computer vision operations from the user interface and makes the system easier to maintain and extend.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 | Object detection |
| Ultralytics | YOLO model and inference framework |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| ByteTrack | Multi-object tracking |
| Streamlit | Interactive web interface |
| NumPy | Numerical and array operations |
| Pytest | Automated testing |

---

## 📁 Project Structure

```text
CodeAlpha_VisionTrack_AI/
│
├── assets/
│   └── styles.css
│
├── config/
│
├── core/
│   ├── detector.py
│   ├── tracker.py
│   └── video_processor.py
│
├── models/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
├── tests/
│   ├── test_detector.py
│   ├── test_gpu.py
│   └── validate_video_tracking.py
│
├── utils/
│
├── docs/
│   └── PROJECT_DOCUMENTATION.md
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- Python 3.13 or a compatible Python version.
- pip package manager.
- Git (optional).
- NVIDIA GPU and compatible CUDA environment for GPU acceleration (optional).

### 1. Clone the Repository

```bash
git clone https://github.com/Muhammedele3sar/CodeAlpha_VisionTrack_AI.git
```

### 2. Navigate to the Project

```bash
cd CodeAlpha_VisionTrack_AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Model Weights

The application requires compatible YOLO model weights.

If the weights are not included in the repository, obtain the configured model weights through the supported Ultralytics model-loading workflow or place the required weights in the location expected by the project configuration.

Do not assume that an empty `models/` directory contains the model file.

---

## 💻 Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

The default address is:

```text
http://localhost:8501
```

Select an available input source and use the application controls to start detection and tracking.

---

## 🖥️ GPU and CUDA Support

VisionTrack AI uses PyTorch for deep learning inference.

When a compatible NVIDIA GPU and CUDA-enabled PyTorch installation are available, the application can use GPU acceleration.

### Check PyTorch and CUDA

Run the following command:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected output on a compatible GPU environment will indicate that CUDA is available and display the detected GPU name.

### CPU Execution

If CUDA is unavailable, use a compatible CPU-based PyTorch installation and the application's supported CPU execution mode.

**Important:** CUDA compatibility depends on the installed PyTorch build, NVIDIA driver, and hardware environment. Installing a CUDA-enabled PyTorch package does not by itself guarantee that GPU acceleration is available.

---

## 🧪 Testing and Validation

The project includes tests and validation scripts for its detection and GPU workflows.

Run the automated tests:

```bash
pytest tests -v
```

Check GPU availability:

```bash
pytest tests/test_gpu.py -v
```

Run the video tracking validation script:

```bash
python tests/validate_video_tracking.py
```

The video validation script may require a suitable input video and the corresponding model configuration.

Test outcomes can vary depending on available model weights, hardware, input sources, and environment configuration.

---

## 🧠 Technical Concepts

### 1. Object Detection

Object detection identifies objects in an image and predicts their locations using bounding boxes.

A detection typically contains:

- Bounding-box coordinates.
- Predicted object class.
- Confidence score.

### 2. YOLOv8

YOLOv8 is an object detection model family designed for efficient visual inference.

The application uses the Ultralytics implementation to load the configured model and perform detection.

### 3. Computer Vision with OpenCV

OpenCV provides image and video processing functionality.

In this project, it supports workflows such as:

- Reading image and video inputs.
- Extracting video frames.
- Processing visual data.
- Drawing detection and tracking results.
- Handling camera input where supported.

### 4. Multi-Object Tracking

Detection identifies objects in individual frames, while tracking attempts to maintain their identities across consecutive frames.

This makes it possible to follow objects throughout a video instead of treating every frame as an independent image.

### 5. ByteTrack

ByteTrack is a multi-object tracking algorithm that associates object detections across video frames.

It uses detection confidence information as part of its association process to help maintain object tracks.

### 6. PyTorch and CUDA

PyTorch provides the deep learning execution framework.

CUDA enables supported NVIDIA GPUs to accelerate compatible tensor operations and model inference.

---

## 🎓 Technical Interview Q&A

### Q1: What is the difference between object detection and object tracking?

**Answer:**

Object detection identifies objects in a frame and locates them using bounding boxes.

Object tracking associates detections across consecutive frames to maintain object identities over time.

### Q2: Why use YOLOv8?

**Answer:**

YOLOv8 provides a practical object detection framework with pretrained models and an accessible inference interface through Ultralytics.

### Q3: Why integrate ByteTrack?

**Answer:**

YOLOv8 detects objects independently in each frame. ByteTrack adds a tracking layer that associates detections across frames and helps maintain consistent tracking identities.

### Q4: What is the role of OpenCV?

**Answer:**

OpenCV handles visual input and image/video processing operations, including frame extraction and drawing detection results.

### Q5: Why use GPU acceleration?

**Answer:**

Deep learning inference can involve substantial computation. A compatible GPU can accelerate supported operations and improve processing throughput compared with CPU execution in suitable workloads.

### Q6: What is the purpose of confidence scores?

**Answer:**

A confidence score represents the model's estimated confidence in a detection. It can be used to filter detections and control which predictions are displayed or passed to subsequent processing stages.

---

## 🔮 Future Improvements

Potential future enhancements include:

1. Additional object detection model support.
2. Advanced tracking algorithms.
3. Object counting and zone-based analytics.
4. Detection event recording and reporting.
5. Live monitoring dashboards.
6. Performance benchmarking across different hardware.
7. Exporting annotated video and tracking statistics.
8. Integration with external camera and surveillance systems.

---

## 📚 Additional Documentation

For deeper technical details, refer to:

- [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md)

---

## 👤 Author & Acknowledgments

**Mohamed Nor**

- **Program:** CodeAlpha Artificial Intelligence Internship
- **Project:** Object Detection and Tracking
- **Track:** Artificial Intelligence
- **Submission Period:** November – December 2026

Developed as part of the CodeAlpha AI Internship, demonstrating practical computer vision, deep learning inference, object tracking, and Python application development.

---

## 📄 License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file if included in the repository.