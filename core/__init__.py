"""Package initialization for core vision models."""
from .detector import ObjectDetector, DetectionResult
from .tracker import ObjectTracker, TrackingResult, TrackedEntity
from .video_processor import VideoProcessor

__all__ = [
    "ObjectDetector",
    "DetectionResult",
    "ObjectTracker",
    "TrackingResult",
    "TrackedEntity",
    "VideoProcessor",
]
