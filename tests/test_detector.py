"""Unit and integration tests for ObjectDetector, ObjectTracker, and VideoProcessor."""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pytest
import torch

from config.settings import DEFAULT_MODEL_PATH
from core.detector import ObjectDetector, DetectionResult
from core.tracker import ObjectTracker, TrackingResult
from utils.file_utils import FileHandler


@pytest.fixture(scope="session")
def sample_image() -> np.ndarray:
    """Create a synthetic RGB test image with distinct shapes simulating objects."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Background
    img[:] = (200, 200, 200)
    # Add colored rectangles
    cv2.rectangle(img, (50, 50), (200, 300), (0, 0, 255), -1)
    cv2.rectangle(img, (300, 100), (450, 400), (255, 0, 0), -1)
    return img


@pytest.fixture(scope="session")
def detector() -> ObjectDetector:
    """Fixture providing initialized ObjectDetector instance."""
    return ObjectDetector(model_path=DEFAULT_MODEL_PATH)


@pytest.fixture(scope="session")
def tracker() -> ObjectTracker:
    """Fixture providing initialized ObjectTracker instance."""
    return ObjectTracker(model_path=DEFAULT_MODEL_PATH, tracker_type="bytetrack.yaml")


class TestObjectDetector:
    """Tests covering YOLO model initialization, inference, and boundary conditions."""

    def test_model_initialization(self, detector: ObjectDetector):
        """Verify model weights load and class labels map correctly."""
        assert detector.model is not None
        assert len(detector.class_names) > 0
        assert 0 in detector.class_names  # 'person' in COCO dataset

    def test_detect_synthetic_image(self, detector: ObjectDetector, sample_image: np.ndarray):
        """Test inference output dataclass format and integrity."""
        result = detector.detect(sample_image, confidence_threshold=0.1)
        assert isinstance(result, DetectionResult)
        assert isinstance(result.boxes, list)
        assert isinstance(result.confidences, list)
        assert isinstance(result.class_names, list)
        assert isinstance(result.annotated_image, np.ndarray)
        assert result.annotated_image.shape == sample_image.shape
        assert result.inference_time_ms > 0

    def test_invalid_image_input(self, detector: ObjectDetector):
        """Verify graceful exception handling on empty or None input."""
        with pytest.raises(ValueError):
            detector.detect(None)  # type: ignore

        with pytest.raises(ValueError):
            detector.detect(np.array([]))


class TestObjectTracker:
    """Tests covering ByteTrack tracking, ID assignment, and trajectory tracking."""

    def test_tracker_initialization(self, tracker: ObjectTracker):
        """Verify tracker setup."""
        assert tracker.model is not None
        assert tracker.tracker_type == "bytetrack.yaml"

    def test_track_consecutive_frames(self, tracker: ObjectTracker, sample_image: np.ndarray):
        """Verify consecutive frame tracking runs and returns valid TrackingResult."""
        tracker.reset()
        # Frame 1
        res1 = tracker.track(sample_image, confidence_threshold=0.1)
        assert isinstance(res1, TrackingResult)
        assert isinstance(res1.annotated_image, np.ndarray)
        assert res1.inference_time_ms > 0

        # Frame 2
        res2 = tracker.track(sample_image, confidence_threshold=0.1)
        assert isinstance(res2, TrackingResult)

    def test_tracker_reset(self, tracker: ObjectTracker):
        """Verify internal state clears properly on reset call."""
        tracker.unique_ids_seen.add(999)
        tracker.reset()
        assert len(tracker.unique_ids_seen) == 0
        assert len(tracker.trajectory_history) == 0


class TestFileUtils:
    """Tests verifying media loading and extension detection."""

    def test_extension_validation(self):
        assert FileHandler.is_image("test.jpg") is True
        assert FileHandler.is_image("test.png") is True
        assert FileHandler.is_image("test.mp4") is False

        assert FileHandler.is_video("movie.mp4") is True
        assert FileHandler.is_video("movie.avi") is True
        assert FileHandler.is_video("movie.jpg") is False
