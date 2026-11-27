"""Video stream and file processing pipeline for Detection and Tracking."""

import time
from pathlib import Path
from typing import Callable, Generator, List, Optional, Tuple, Union, Dict, Any
import cv2
import numpy as np

from config.settings import OUTPUTS_DIR, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_IOU_THRESHOLD
from core.detector import ObjectDetector
from core.tracker import ObjectTracker, TrackingResult
from utils.file_utils import FileHandler
from utils.metrics import PerformanceTracker, DetectionStatistics


class VideoProcessor:
    """Processes video files and live camera streams frame-by-frame."""

    def __init__(
        self,
        tracker: Optional[ObjectTracker] = None,
        detector: Optional[ObjectDetector] = None,
    ) -> None:
        """Initialize video processor.

        Args:
            tracker: ObjectTracker instance for temporal tracking.
            detector: ObjectDetector instance for single frame detection.
        """
        self.tracker = tracker or ObjectTracker()
        self.detector = detector or ObjectDetector()
        self.perf_tracker = PerformanceTracker()

    def process_video_file(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        enable_tracking: bool = True,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        classes: Optional[List[int]] = None,
        progress_callback: Optional[Callable[[int, int, float, Dict[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        """Process an entire video file from disk, write annotated output, and report progress.

        Args:
            video_path: Input video file path.
            output_path: Destination path for annotated MP4 video.
            enable_tracking: If True, uses ByteTrack tracking; otherwise single-frame detection.
            confidence_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            classes: Optional class IDs filter.
            progress_callback: Optional callable(current_frame, total_frames, fps, stats) -> bool (return False to stop).

        Returns:
            Dict containing processing metrics and summary statistics.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file does not exist: {video_path}")

        # Extract video properties
        width, height, fps, total_frames = FileHandler.get_video_properties(video_path)

        # Output video path
        if not output_path:
            output_filename = f"processed_{video_path.stem}.mp4"
            output_path = OUTPUTS_DIR / output_filename
        else:
            output_path = Path(output_path)

        cap = cv2.VideoCapture(str(video_path))
        writer = FileHandler.prepare_video_writer(output_path, width, height, fps)

        if enable_tracking:
            self.tracker.reset()

        self.perf_tracker.reset()
        frame_idx = 0
        all_detected_classes: List[str] = []

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                self.perf_tracker.start_frame()

                if enable_tracking:
                    result = self.tracker.track(
                        frame=frame,
                        confidence_threshold=confidence_threshold,
                        iou_threshold=iou_threshold,
                        classes=classes,
                    )
                    annotated_frame = result.annotated_image
                    current_classes = [e.class_name for e in result.tracked_entities]
                    unique_tracks = result.cumulative_unique_ids
                    active_tracks = result.total_active_tracks
                else:
                    det_result = self.detector.detect(
                        image=frame,
                        confidence_threshold=confidence_threshold,
                        iou_threshold=iou_threshold,
                        classes=classes,
                    )
                    annotated_frame = det_result.annotated_image
                    current_classes = det_result.class_names
                    unique_tracks = 0
                    active_tracks = det_result.total_detections

                all_detected_classes.extend(current_classes)
                writer.write(annotated_frame)
                self.perf_tracker.end_frame()

                frame_idx += 1
                current_fps = self.perf_tracker.get_current_fps()

                if progress_callback is not None:
                    stats_payload = {
                        "frame_idx": frame_idx,
                        "fps": current_fps,
                        "active_count": active_tracks,
                        "unique_count": unique_tracks,
                        "current_classes": current_classes,
                    }
                    should_continue = progress_callback(
                        frame_idx, total_frames, current_fps, stats_payload
                    )
                    if should_continue is False:
                        break

        finally:
            cap.release()
            writer.release()

        return {
            "output_path": str(output_path),
            "total_frames_processed": frame_idx,
            "average_fps": self.perf_tracker.get_current_fps(),
            "average_latency_ms": self.perf_tracker.get_average_latency_ms(),
            "total_unique_tracks": len(self.tracker.unique_ids_seen) if enable_tracking else 0,
            "detected_classes_summary": DetectionStatistics.summarize_detections(all_detected_classes),
        }

    def process_camera_frame(
        self,
        frame: np.ndarray,
        enable_tracking: bool = True,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        classes: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process a single real-time webcam frame.

        Args:
            frame: Video frame numpy array.
            enable_tracking: Use ByteTrack vs Single Frame detection.
            confidence_threshold: Minimum confidence.
            iou_threshold: NMS IoU threshold.
            classes: Optional class IDs list filter.

        Returns:
            Tuple of (annotated_frame, frame_statistics_dict).
        """
        self.perf_tracker.start_frame()

        if enable_tracking:
            result = self.tracker.track(
                frame=frame,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                classes=classes,
            )
            annotated_frame = result.annotated_image
            entities = result.tracked_entities
            class_names = [e.class_name for e in entities]
            active_count = result.total_active_tracks
            unique_count = result.cumulative_unique_ids
            inference_ms = result.inference_time_ms
        else:
            det_result = self.detector.detect(
                image=frame,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                classes=classes,
            )
            annotated_frame = det_result.annotated_image
            class_names = det_result.class_names
            active_count = det_result.total_detections
            unique_count = 0
            inference_ms = det_result.inference_time_ms

        self.perf_tracker.end_frame()
        fps = self.perf_tracker.get_current_fps()

        stats = {
            "fps": fps,
            "inference_time_ms": inference_ms,
            "active_objects": active_count,
            "unique_tracked_objects": unique_count,
            "detected_classes": class_names,
            "class_summary": DetectionStatistics.summarize_detections(class_names),
        }

        return annotated_frame, stats
