"""Core YOLO Object Detector using Ultralytics YOLOv8 with CUDA GPU acceleration."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config.settings import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MODEL_PATH,
    BOUNDING_BOX_THICKNESS,
    TEXT_FONT_SCALE,
    TEXT_THICKNESS,
    MODELS_DIR,
)
from utils.gpu_utils import GPUManager


@dataclass
class DetectionResult:
    """Encapsulates detection outputs for a single image/frame."""

    boxes: List[Tuple[int, int, int, int]]  # [x1, y1, x2, y2]
    confidences: List[float]
    class_ids: List[int]
    class_names: List[str]
    annotated_image: np.ndarray
    inference_time_ms: float

    @property
    def total_detections(self) -> int:
        return len(self.boxes)


class ObjectDetector:
    """Manages YOLO model loading, warm-up, inference, and rendering."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        half_precision: bool = False,
    ) -> None:
        """Initialize YOLO detector.

        Args:
            model_path: Path to .pt model weights. If not provided, uses DEFAULT_MODEL_PATH.
            device: '0' for CUDA or 'cpu'. If None, auto-selects GPU when available.
            half_precision: Use FP16 half precision when running on CUDA Tensor Cores.
        """
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.device = device or GPUManager.select_best_device()
        self.half_precision = half_precision and self.device != "cpu" and torch.cuda.is_available()

        self._load_model()
        self._generate_class_colors()

    def _load_model(self) -> None:
        """Load YOLO model checkpoint into memory with error handling."""
        # Check if local model exists; if not, attempt download to MODELS_DIR
        if not self.model_path.exists():
            model_name = self.model_path.name
            try:
                # Ultralytics will fetch weights automatically
                self.model = YOLO(model_name)
                # Ensure it saves in MODELS_DIR
                if not self.model_path.exists():
                    root_model = Path(model_name)
                    if root_model.exists():
                        import shutil
                        shutil.move(str(root_model), str(self.model_path))
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load YOLO model from '{self.model_path}': {e}"
                )
        else:
            self.model = YOLO(str(self.model_path))

        # Explicitly move model weights to the target execution device
        if self.device != "cpu":
            target_device = f"cuda:{self.device}" if str(self.device).isdigit() else self.device
            self.model.to(target_device)

        # Class names map: id -> label
        self.class_names: Dict[int, str] = self.model.names

    def _generate_class_colors(self) -> None:
        """Generate distinct, deterministic, vibrant RGB/BGR colors for each class."""
        np.random.seed(42)  # Deterministic seed for reproducible class colors
        num_classes = len(self.class_names) if hasattr(self, "class_names") else 80
        # Generate random distinct colors
        colors = np.random.randint(60, 255, size=(num_classes, 3), dtype=np.uint8)
        self.colors = [tuple(int(c) for c in color) for color in colors]

    def warmup(self, img_size: int = DEFAULT_IMAGE_SIZE) -> None:
        """Execute a warm-up inference to compile CUDA kernels and allocate GPU memory."""
        dummy_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        try:
            _ = self.model.predict(
                source=dummy_img,
                device=self.device,
                half=self.half_precision,
                verbose=False,
            )
        except Exception:
            pass

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        classes: Optional[List[int]] = None,
        imgsz: int = DEFAULT_IMAGE_SIZE,
    ) -> DetectionResult:
        """Perform object detection on an image.

        Args:
            image: BGR image numpy ndarray.
            confidence_threshold: Minimum detection confidence (0.0 to 1.0).
            iou_threshold: NMS IoU threshold (0.0 to 1.0).
            classes: Optional list of class IDs to filter.
            imgsz: Inference image size.

        Returns:
            DetectionResult containing boxes, classes, confidences, and rendered frame.
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty or invalid.")

        start_time = time.perf_counter()

        # Run inference using Ultralytics predict
        predict_kwargs = {
            "source": image,
            "conf": confidence_threshold,
            "iou": iou_threshold,
            "classes": classes,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self.half_precision:
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        boxes_list: List[Tuple[int, int, int, int]] = []
        confidences_list: List[float] = []
        class_ids_list: List[int] = []
        class_names_list: List[str] = []

        annotated_img = image.copy()

        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy().astype(float)
                c_ids = boxes.cls.cpu().numpy().astype(int)

                for box, conf, cid in zip(xyxy, confs, c_ids):
                    x1, y1, x2, y2 = box
                    boxes_list.append((x1, y1, x2, y2))
                    confidences_list.append(round(float(conf), 3))
                    class_ids_list.append(int(cid))
                    class_name = self.class_names.get(int(cid), f"class_{cid}")
                    class_names_list.append(class_name)

                    # Draw clean, professional bounding box
                    color = self.colors[int(cid) % len(self.colors)]
                    cv2.rectangle(
                        annotated_img,
                        (x1, y1),
                        (x2, y2),
                        color,
                        BOUNDING_BOX_THICKNESS,
                    )

                    # Text label with backdrop for high contrast
                    label = f"{class_name} {conf:.2f}"
                    (w, h), baseline = cv2.getTextSize(
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        TEXT_FONT_SCALE,
                        TEXT_THICKNESS,
                    )
                    top_y = max(y1, h + 10)
                    cv2.rectangle(
                        annotated_img,
                        (x1, top_y - h - 6),
                        (x1 + w + 4, top_y + baseline - 4),
                        color,
                        cv2.FILLED,
                    )
                    # Contrast text color (white or black depending on brightness)
                    text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
                    cv2.putText(
                        annotated_img,
                        label,
                        (x1 + 2, top_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        TEXT_FONT_SCALE,
                        text_color,
                        1,
                        cv2.LINE_AA,
                    )

        return DetectionResult(
            boxes=boxes_list,
            confidences=confidences_list,
            class_ids=class_ids_list,
            class_names=class_names_list,
            annotated_image=annotated_img,
            inference_time_ms=round(inference_time_ms, 2),
        )
