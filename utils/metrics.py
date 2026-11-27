"""Performance metrics tracking, FPS estimation, and detection statistics."""

import time
from collections import deque, Counter
from typing import Dict, List, Optional, Any, Union
import numpy as np


class PerformanceTracker:
    """Tracks latency, computes rolling FPS, and aggregates object statistics."""

    def __init__(self, window_size: int = 30) -> None:
        """Initialize performance tracker.

        Args:
            window_size: Number of recent frames to calculate smoothed FPS over.
        """
        self.window_size: int = window_size
        self.frame_times: deque = deque(maxlen=window_size)
        self.start_time: float = time.perf_counter()
        self.total_frames: int = 0
        self.last_timestamp: Optional[float] = None

    def start_frame(self) -> None:
        """Record beginning of a frame processing cycle."""
        self.last_timestamp = time.perf_counter()

    def end_frame(self) -> float:
        """Record completion of frame processing and return instantaneous latency.

        Returns:
            Inference and rendering latency in seconds.
        """
        if self.last_timestamp is None:
            return 0.0

        latency = time.perf_counter() - self.last_timestamp
        self.frame_times.append(latency)
        self.total_frames += 1
        return latency

    def get_current_fps(self) -> float:
        """Compute rolling average frames per second (FPS).

        Returns:
            Current average FPS float.
        """
        if not self.frame_times:
            return 0.0
        avg_latency = sum(self.frame_times) / len(self.frame_times)
        return round(1.0 / avg_latency, 1) if avg_latency > 0 else 0.0

    def get_average_latency_ms(self) -> float:
        """Compute average latency in milliseconds.

        Returns:
            Average latency in milliseconds.
        """
        if not self.frame_times:
            return 0.0
        avg_latency = sum(self.frame_times) / len(self.frame_times)
        return round(avg_latency * 1000.0, 2)

    def reset(self) -> None:
        """Reset frame history and metrics."""
        self.frame_times.clear()
        self.total_frames = 0
        self.start_time = time.perf_counter()
        self.last_timestamp = None


class DetectionStatistics:
    """Aggregates and formats object classification and tracking counts."""

    @staticmethod
    def summarize_detections(class_names: List[str], confidences: Optional[List[float]] = None) -> Dict[str, Any]:
        """Summarize current frame detection list into frequency counts and mean confidence.

        Args:
            class_names: List of predicted class strings.
            confidences: Optional list of confidence floats.

        Returns:
            Dict containing counts per class, total count, and mean confidence.
        """
        counts = Counter(class_names)
        mean_conf = round(float(np.mean(confidences)), 3) if confidences and len(confidences) > 0 else 0.0
        
        return {
            "total_detected": len(class_names),
            "class_counts": dict(counts),
            "mean_confidence": mean_conf,
        }

    @staticmethod
    def summarize_tracking(unique_tracked_ids: set, class_id_mapping: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
        """Summarize unique tracked entities across a video session.

        Args:
            unique_tracked_ids: Set of unique integer or string tracker IDs observed.
            class_id_mapping: Optional mapping of track_id to class name.

        Returns:
            Dict with total unique tracked objects and breakdown if available.
        """
        summary = {
            "total_unique_tracks": len(unique_tracked_ids),
            "unique_ids": sorted(list(unique_tracked_ids)),
        }
        
        if class_id_mapping:
            class_breakdown = Counter(class_id_mapping.values())
            summary["tracked_class_breakdown"] = dict(class_breakdown)
            
        return summary
