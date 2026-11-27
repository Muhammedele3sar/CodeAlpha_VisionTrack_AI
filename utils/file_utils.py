"""File handling, media conversion, and video export utilities."""

import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np
from PIL import Image

from config.settings import OUTPUTS_DIR, SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS


class FileHandler:
    """Safely handles user uploaded media files and outputs."""

    @staticmethod
    def save_uploaded_file(uploaded_file, destination_dir: Optional[Path] = None) -> Path:
        """Save a Streamlit UploadedFile to local storage with a collision-free name.

        Args:
            uploaded_file: Streamlit file buffer.
            destination_dir: Target directory (defaults to OUTPUTS_DIR).

        Returns:
            Path to saved file.
        """
        dest_dir = destination_dir or OUTPUTS_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)

        suffix = Path(uploaded_file.name).suffix.lower()
        unique_filename = f"upload_{uuid.uuid4().hex[:8]}{suffix}"
        target_path = dest_dir / unique_filename

        with open(target_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        return target_path

    @staticmethod
    def is_image(filename_or_path: str) -> bool:
        """Verify if a filename has a supported image extension."""
        ext = Path(filename_or_path).suffix.lstrip(".").lower()
        return ext in SUPPORTED_IMAGE_EXTENSIONS

    @staticmethod
    def is_video(filename_or_path: str) -> bool:
        """Verify if a filename has a supported video extension."""
        ext = Path(filename_or_path).suffix.lstrip(".").lower()
        return ext in SUPPORTED_VIDEO_EXTENSIONS

    @staticmethod
    def load_image_cv2(image_input) -> np.ndarray:
        """Load an image from path, buffer, or PIL image into BGR numpy array.

        Args:
            image_input: File path, bytes, or PIL Image.

        Returns:
            BGR image as numpy ndarray.
        """
        if isinstance(image_input, (str, Path)):
            img = cv2.imread(str(image_input))
            if img is None:
                raise ValueError(f"Unable to read image from path: {image_input}")
            return img
        elif isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input)
            return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Failed to decode image from raw bytes.")
            return img
        elif isinstance(image_input, np.ndarray):
            return image_input
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

    @staticmethod
    def get_video_properties(video_path: Path) -> Tuple[int, int, float, int]:
        """Extract frame dimensions, FPS, and frame count of a video file.

        Args:
            video_path: Path to video file.

        Returns:
            Tuple of (width, height, fps, total_frames).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        return width, height, fps, total_frames

    @staticmethod
    def prepare_video_writer(
        output_path: Path, width: int, height: int, fps: float
    ) -> cv2.VideoWriter:
        """Instantiate an OpenCV VideoWriter configured with MP4V / H264 codec.

        Args:
            output_path: Destination path for written video.
            width: Frame width.
            height: Frame height.
            fps: Frame rate.

        Returns:
            cv2.VideoWriter object.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # mp4v fourcc provides broad cross-platform support without requiring external ffmpeg binary
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        return writer
