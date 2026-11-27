"""Object Tracker using ByteTrack via Ultralytics YOLO tracking engine."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import cv2
import numpy as np
from ultralytics import YOLO

from config.settings import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MODEL_PATH,
    BOUNDING_BOX_THICKNESS,
    TEXT_FONT_SCALE,
    TEXT_THICKNESS,
)
from utils.gpu_utils import GPUManager


@dataclass
class TrackedEntity:
    """Represents a single tracked object in the current frame."""

    track_id: int
    box: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class TrackingResult:
    """Encapsulates tracking outputs for a single video frame."""

    tracked_entities: List[TrackedEntity]
    total_active_tracks: int
    cumulative_unique_ids: int
    annotated_image: np.ndarray
    inference_time_ms: float


class ObjectTracker:
    """Performs multi-object tracking across video frames using ByteTrack."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        tracker_type: str = "bytetrack.yaml",
        device: Optional[str] = None,
        half_precision: bool = False,
    ) -> None:
        """Initialize tracker with YOLO model and tracking algorithm.

        Args:
            model_path: Path to YOLO weights.
            tracker_type: Tracking configuration ('bytetrack.yaml' or 'botsort.yaml').
            device: '0' for CUDA or 'cpu'.
            half_precision: Enable FP16 half precision.
        """
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.tracker_type = tracker_type
        self.device = device or GPUManager.select_best_device()
        self.half_precision = half_precision and self.device != "cpu"

        self.model = YOLO(str(self.model_path))
        if self.device != "cpu":
            target_device = f"cuda:{self.device}" if str(self.device).isdigit() else self.device
            self.model.to(target_device)
        self.class_names: Dict[int, str] = self.model.names

        # Tracking state
        self.unique_ids_seen: Set[int] = set()
        self.track_class_mapping: Dict[int, str] = {}
        self.trajectory_history: Dict[int, List[Tuple[int, int]]] = {}

        # Colors based on track IDs
        np.random.seed(1337)
        self.track_colors = [
            tuple(int(c) for c in np.random.randint(60, 255, size=3))
            for _ in range(500)
        ]

    def reset(self) -> None:
        """Reset internal tracking IDs and trajectories."""
        self.unique_ids_seen.clear()
        self.track_class_mapping.clear()
        self.trajectory_history.clear()

    def track(
        self,
        frame: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        classes: Optional[List[int]] = None,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        draw_trajectories: bool = True,
    ) -> TrackingResult:
        """Run ByteTrack tracking on a video frame.

        Args:
            frame: BGR video frame numpy ndarray.
            confidence_threshold: Confidence filter threshold.
            iou_threshold: IoU NMS threshold.
            classes: Optional class IDs list filter.
            imgsz: Input resolution size.
            draw_trajectories: Whether to draw past motion paths for tracked objects.

        Returns:
            TrackingResult dataclass containing tracked entities and annotated frame.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or invalid.")

        start_time = time.perf_counter()

        # Execute tracking using ultralytics track method with persist=True
        track_kwargs = {
            "source": frame,
            "persist": True,
            "tracker": self.tracker_type,
            "conf": confidence_threshold,
            "iou": iou_threshold,
            "classes": classes,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self.half_precision:
            track_kwargs["half"] = True

        results = self.model.track(**track_kwargs)

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0
        annotated_frame = frame.copy()
        entities: List[TrackedEntity] = []

        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy().astype(float)
                c_ids = boxes.cls.cpu().numpy().astype(int)
                # track_ids might be None if ByteTrack hasn't confirmed a track yet
                t_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else [None] * len(boxes)
                )

                for box, conf, cid, tid in zip(xyxy, confs, c_ids, t_ids):
                    x1, y1, x2, y2 = box
                    class_name = self.class_names.get(int(cid), f"class_{cid}")

                    if tid is not None:
                        track_id = int(tid)
                        self.unique_ids_seen.add(track_id)
                        self.track_class_mapping[track_id] = class_name

                        # Record trajectory centroid
                        center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
                        if track_id not in self.trajectory_history:
                            self.trajectory_history[track_id] = []
                        self.trajectory_history[track_id].append(center_pt)
                        if len(self.trajectory_history[track_id]) > 30:
                            self.trajectory_history[track_id].pop(0)

                        color = self.track_colors[track_id % len(self.track_colors)]
                        label = f"ID:{track_id} {class_name} {conf:.2f}"
                    else:
                        track_id = -1
                        color = (180, 180, 180)
                        label = f"{class_name} {conf:.2f}"

                    entities.append(
                        TrackedEntity(
                            track_id=track_id,
                            box=(x1, y1, x2, y2),
                            confidence=round(float(conf), 3),
                            class_id=int(cid),
                            class_name=class_name,
                        )
                    )

                    # Draw Bounding Box
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        BOUNDING_BOX_THICKNESS,
                    )

                    # Draw text label with backdrop
                    (w, h), baseline = cv2.getTextSize(
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        TEXT_FONT_SCALE,
                        TEXT_THICKNESS,
                    )
                    top_y = max(y1, h + 10)
                    cv2.rectangle(
                        annotated_frame,
                        (x1, top_y - h - 6),
                        (x1 + w + 4, top_y + baseline - 4),
                        color,
                        cv2.FILLED,
                    )
                    text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1 + 2, top_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        TEXT_FONT_SCALE,
                        text_color,
                        1,
                        cv2.LINE_AA,
                    )

                    # Draw trajectory path
                    if draw_trajectories and tid is not None:
                        points = self.trajectory_history.get(track_id, [])
                        for i in range(1, len(points)):
                            if points[i - 1] is None or points[i] is None:
                                continue
                            thickness = int(np.sqrt(20 / float(i + 1)) * 1.5) + 1
                            cv2.line(
                                annotated_frame,
                                points[i - 1],
                                points[i],
                                color,
                                max(1, thickness),
                            )

        return TrackingResult(
            tracked_entities=entities,
            total_active_tracks=len(entities),
            cumulative_unique_ids=len(self.unique_ids_seen),
            annotated_image=annotated_frame,
            inference_time_ms=round(inference_time_ms, 2),
        )
