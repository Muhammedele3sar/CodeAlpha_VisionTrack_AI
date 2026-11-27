"""System-wide configuration and settings for Object Detection & Tracking."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

# Base Project Paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = BASE_DIR / "config"
CORE_DIR: Path = BASE_DIR / "core"
UTILS_DIR: Path = BASE_DIR / "utils"
ASSETS_DIR: Path = BASE_DIR / "assets"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Ensure output directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Default Model Settings
DEFAULT_MODEL_NAME: str = "yolov8n.pt"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / DEFAULT_MODEL_NAME

# Available Models in the application
AVAILABLE_MODELS: Dict[str, str] = {
    "YOLOv8 Nano (Fastest, ~3.2M params)": "yolov8n.pt",
    "YOLOv8 Small (Balanced, ~11.2M params)": "yolov8s.pt",
    "YOLOv8 Medium (High Accuracy, ~25.9M params)": "yolov8m.pt",
}

# Supported Trackers
AVAILABLE_TRACKERS: Dict[str, str] = {
    "ByteTrack (Fast & Robust, Low Occlusion Loss)": "bytetrack.yaml",
    "BoT-SORT (Camera Motion Compensation)": "botsort.yaml",
}

# Detection Defaults
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.35
DEFAULT_IOU_THRESHOLD: float = 0.45
DEFAULT_IMAGE_SIZE: int = 640

# Media Configuration
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = ("jpg", "jpeg", "png", "bmp", "webp")
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = ("mp4", "avi", "mov", "mkv", "webm")

# Display & Color Configuration
BOUNDING_BOX_THICKNESS: int = 2
TEXT_FONT_SCALE: float = 0.55
TEXT_THICKNESS: int = 2

# Hardware / VRAM Optimization Guidelines for 6GB RTX 3050 Laptop
MAX_VRAM_RESERVE_RATIO: float = 0.80  # Don't exceed 80% to maintain Windows desktop compositor stability
HALF_PRECISION_SUPPORTED: bool = True  # FP16 acceleration on Tensor Cores
