"""Real-Time Object Detection and Tracking Dashboard.

Built with Ultralytics YOLOv8, ByteTrack, PyTorch CUDA, OpenCV, and Streamlit.
CodeAlpha Artificial Intelligence Internship Submission.
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from config.settings import (
    AVAILABLE_MODELS,
    AVAILABLE_TRACKERS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MODEL_NAME,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from core.detector import ObjectDetector, DetectionResult
from core.tracker import ObjectTracker, TrackingResult
from core.video_processor import VideoProcessor
from utils.file_utils import FileHandler
from utils.gpu_utils import GPUManager

# Streamlit Page Setup
st.set_page_config(
    page_title="VisionTrack AI | Real-time Object Detection & Tracking",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load Custom CSS Theme
css_path = PROJECT_ROOT / "assets" / "styles.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Cache Model Instances to avoid reloading weights across Streamlit reruns
@st.cache_resource(show_spinner="Loading YOLO Neural Network into memory...")
def load_detector(model_choice: str, use_gpu: bool, half_precision: bool) -> ObjectDetector:
    """Initialize and cache the YOLO ObjectDetector."""
    model_filename = AVAILABLE_MODELS.get(model_choice, DEFAULT_MODEL_NAME)
    model_path = MODELS_DIR / model_filename
    device = "0" if use_gpu else "cpu"
    detector = ObjectDetector(
        model_path=model_path,
        device=device,
        half_precision=half_precision,
    )
    detector.warmup()
    return detector


@st.cache_resource(show_spinner="Configuring ByteTrack Tracking Engine...")
def load_tracker(
    model_choice: str, tracker_choice: str, use_gpu: bool, half_precision: bool
) -> ObjectTracker:
    """Initialize and cache the ByteTrack ObjectTracker."""
    model_filename = AVAILABLE_MODELS.get(model_choice, DEFAULT_MODEL_NAME)
    model_path = MODELS_DIR / model_filename
    tracker_config = AVAILABLE_TRACKERS.get(tracker_choice, "bytetrack.yaml")
    device = "0" if use_gpu else "cpu"
    tracker = ObjectTracker(
        model_path=model_path,
        tracker_type=tracker_config,
        device=device,
        half_precision=half_precision,
    )
    return tracker


def render_sidebar():
    """Render sidebar controls and parameters."""
    with st.sidebar:
        st.title("🎯 VisionTrack AI")
        st.caption("CodeAlpha AI Internship — Object Detection & Tracking")
        st.markdown("---")

        # Mode Selection
        app_mode = st.radio(
            "Select Processing Mode",
            ("📊 Dashboard & Diagnostics", "🖼️ Image Detection", "🎬 Video Tracking", "📹 Live Webcam"),
            index=0,
        )

        st.markdown("---")
        st.subheader("⚙️ Model & Hardware")

        # Hardware Info Pill
        gpu_info = GPUManager.get_device_info()
        if gpu_info["available"]:
            st.markdown(
                f'<span class="badge-gpu">⚡ CUDA GPU: {gpu_info["name"]}</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"VRAM: {gpu_info['allocated_memory_gb']} GB used / {gpu_info['total_memory_gb']} GB total"
            )
        else:
            st.markdown(
                '<span class="badge-cpu">⚠️ CPU Mode (No CUDA GPU Detected)</span>',
                unsafe_allow_html=True,
            )

        # Hardware toggles
        use_gpu = st.checkbox(
            "Enable GPU Acceleration (CUDA)",
            value=gpu_info["available"],
            disabled=not gpu_info["available"],
        )
        use_fp16 = st.checkbox(
            "Enable FP16 Half-Precision",
            value=use_gpu and gpu_info["available"],
            disabled=not use_gpu,
            help="Accelerates inference on NVIDIA RTX Tensor Cores and lowers VRAM footprint.",
        )

        # Model Selector
        model_choice = st.selectbox(
            "YOLO Architecture",
            options=list(AVAILABLE_MODELS.keys()),
            index=0,
        )

        # Tracker Selector
        tracker_choice = st.selectbox(
            "Tracking Algorithm",
            options=list(AVAILABLE_TRACKERS.keys()),
            index=0,
        )

        st.markdown("---")
        st.subheader("🎛️ Detection Hyperparameters")

        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=1.00,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.05,
            help="Discard detections below this prediction certainty.",
        )

        iou_threshold = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=1.00,
            value=DEFAULT_IOU_THRESHOLD,
            step=0.05,
            help="Non-Maximum Suppression overlap threshold to remove duplicate boxes.",
        )

        return (
            app_mode,
            model_choice,
            tracker_choice,
            use_gpu,
            use_fp16,
            confidence_threshold,
            iou_threshold,
        )


def render_dashboard_view(gpu_info: Dict):
    """Render project status, architecture, and system diagnostics."""
    st.markdown("## 📊 System Overview & Neural Telemetry")
    st.write(
        "Welcome to the **VisionTrack AI Engine**. This platform pairs **Ultralytics YOLOv8** "
        "convolutional object detection with **ByteTrack** multi-object association and tracking."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Compute Device</div>
                <div class="metric-value">{gpu_info['device'].upper()}</div>
                <div class="metric-delta">CUDA Version: {gpu_info['cuda_version']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">GPU Hardware</div>
                <div class="metric-value">{gpu_info['name']}</div>
                <div class="metric-delta">Architecture Compute: {gpu_info['compute_capability']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-label">Dedicated VRAM</div>
                <div class="metric-value">{gpu_info['total_memory_gb']} GB</div>
                <div class="metric-delta">Available: {gpu_info['free_memory_gb']} GB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            """
            <div class="metric-container">
                <div class="metric-label">Tracking Engine</div>
                <div class="metric-value">ByteTrack</div>
                <div class="metric-delta">Kalman Filter + IoU Hungarian</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🧠 Architectural Pipeline")
    st.markdown(
        """
        ```
        Input Frame / Video Stream
                   │
                   ▼
        ┌─────────────────────────────────────────────────────────┐
        │ 1. Preprocessing: Letterbox Resizing & FP16 Normalization│
        └─────────────────────────────────────────────────────────┘
                   │
                   ▼
        ┌─────────────────────────────────────────────────────────┐
        │ 2. YOLOv8 Deep Feature Extraction & Anchor-Free Head   │
        └─────────────────────────────────────────────────────────┘
                   │
                   ▼
        ┌─────────────────────────────────────────────────────────┐
        │ 3. Non-Maximum Suppression (NMS) Filtering by IoU       │
        └─────────────────────────────────────────────────────────┘
                   │
                   ▼
        ┌─────────────────────────────────────────────────────────┐
        │ 4. ByteTrack: Two-Stage Association (High & Low Conf)   │
        │    - Kalman State Prediction: [x, y, aspect_ratio, h]   │
        │    - Hungarian Maximum Bipartite Matching               │
        └─────────────────────────────────────────────────────────┘
                   │
                   ▼
        Output Annotated Frame + Trajectory History + Metrics
        ```
        """
    )


def render_image_view(
    detector: ObjectDetector, confidence_threshold: float, iou_threshold: float
):
    """Render Image Detection View."""
    st.markdown("## 🖼️ High-Resolution Static Image Detection")
    st.write(
        "Upload any digital image (JPG, PNG, WEBP, BMP) to locate, classify, and score objects."
    )

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is not None:
        # Load and convert image
        image = Image.open(uploaded_file)
        img_bgr = FileHandler.load_image_cv2(image)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with st.spinner("Processing image through YOLO neural network..."):
            result: DetectionResult = detector.detect(
                image=img_bgr,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
            )

        with col2:
            st.subheader("Annotated Detection")
            # Convert BGR back to RGB for Streamlit rendering
            annotated_rgb = cv2.cvtColor(result.annotated_image, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("---")
        # Statistics Row
        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.metric("Total Objects Detected", result.total_detections)
        with mcol2:
            st.metric("Inference Latency", f"{result.inference_time_ms} ms")
        with mcol3:
            st.metric(
                "Execution Device",
                "CUDA GPU" if detector.device != "cpu" else "Host CPU",
            )

        if result.total_detections > 0:
            st.subheader("📋 Detection Details")
            df = pd.DataFrame(
                {
                    "Object Class": result.class_names,
                    "Confidence Score": result.confidences,
                    "Bounding Box [x1, y1, x2, y2]": [
                        str(b) for b in result.boxes
                    ],
                }
            )
            st.dataframe(df, use_container_width=True)

            # Download Processed Image Button
            out_img_pil = Image.fromarray(annotated_rgb)
            out_buffer = Path(OUTPUTS_DIR) / f"detected_{uploaded_file.name}"
            out_img_pil.save(out_buffer)
            with open(out_buffer, "rb") as file:
                st.download_button(
                    label="📥 Download Annotated Image",
                    data=file,
                    file_name=f"detected_{uploaded_file.name}",
                    mime="image/jpeg",
                )
        else:
            st.info("No objects detected above the selected confidence threshold.")


def render_video_view(
    tracker: ObjectTracker,
    detector: ObjectDetector,
    confidence_threshold: float,
    iou_threshold: float,
):
    """Render Video File Tracking View."""
    st.markdown("## 🎬 Video Object Tracking & Trajectory Analysis")
    st.write(
        "Upload a video file (MP4, AVI, MOV) to execute temporal object tracking with persistent tracking IDs."
    )

    uploaded_video = st.file_uploader(
        "Upload Video File", type=["mp4", "avi", "mov", "mkv"]
    )

    enable_tracking = st.checkbox("Enable ByteTrack Tracking IDs", value=True)
    draw_paths = st.checkbox("Draw Motion Trajectory Paths", value=True)

    if uploaded_video is not None:
        temp_input_path = FileHandler.save_uploaded_file(uploaded_video)
        st.video(str(temp_input_path))

        if st.button("🚀 Process Video", type="primary"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            preview_frame = st.empty()

            video_processor = VideoProcessor(tracker=tracker, detector=detector)

            # Define live UI progress callback
            def on_progress(current, total, fps, stats):
                progress = min(current / max(1, total), 1.0)
                progress_bar.progress(progress)
                status_text.markdown(
                    f"**Processing Frame:** {current}/{total} | **Speed:** {fps:.1f} FPS | "
                    f"**Active Entities:** {stats['active_count']} | **Cumulative Unique IDs:** {stats['unique_count']}"
                )
                return True

            output_file = OUTPUTS_DIR / f"tracked_{Path(uploaded_video.name).stem}.mp4"

            with st.spinner("Processing video frames and running ByteTrack association..."):
                start_proc = time.perf_counter()
                results = video_processor.process_video_file(
                    video_path=temp_input_path,
                    output_path=output_file,
                    enable_tracking=enable_tracking,
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                    progress_callback=on_progress,
                )
                total_time = round(time.perf_counter() - start_proc, 2)

            st.success(f"✅ Video processing complete in {total_time}s!")

            # Metric Summary
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Processed Frames", results["total_frames_processed"])
            c2.metric("Average Speed", f"{results['average_fps']:.1f} FPS")
            c3.metric("Latency / Frame", f"{results['average_latency_ms']} ms")
            c4.metric("Unique Tracked Objects", results["total_unique_tracks"])

            # Download Video Button
            with open(results["output_path"], "rb") as f:
                st.download_button(
                    label="📥 Download Tracked Video (MP4)",
                    data=f,
                    file_name=f"tracked_{uploaded_video.name}",
                    mime="video/mp4",
                )


def render_webcam_view(
    tracker: ObjectTracker,
    detector: ObjectDetector,
    confidence_threshold: float,
    iou_threshold: float,
):
    """Render Real-Time Live Webcam Stream View."""
    st.markdown("## 📹 Real-Time Live Webcam Detection & Tracking")
    st.write(
        "Capture video from your connected camera and inspect real-time bounding boxes, class labels, and tracking IDs."
    )

    col_ctrl, col_stats = st.columns([1, 2])
    with col_ctrl:
        camera_id = st.number_input("Camera Index", min_value=0, max_value=5, value=0)
        enable_tracking = st.checkbox("Enable Tracking IDs", value=True, key="cam_track")
        run_cam = st.toggle("🔴 Start Camera Stream", value=False)

    stream_placeholder = st.empty()
    stats_placeholder = st.empty()

    if run_cam:
        cap = cv2.VideoCapture(int(camera_id))
        if not cap.isOpened():
            st.error(
                f"❌ Unable to access camera device at index {camera_id}. "
                "Ensure your webcam is connected and not currently used by another application."
            )
            return

        processor = VideoProcessor(tracker=tracker, detector=detector)

        try:
            while run_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Failed to capture frame from webcam.")
                    break

                annotated_frame, stats = processor.process_camera_frame(
                    frame=frame,
                    enable_tracking=enable_tracking,
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                )

                # Convert to RGB for Streamlit display
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                stream_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                stats_placeholder.markdown(
                    f"""
                    <div style="display: flex; gap: 16px; margin-top: 10px;">
                        <span class="badge-gpu">⚡ {stats['fps']:.1f} FPS</span>
                        <span class="badge-gpu">Latency: {stats['inference_time_ms']} ms</span>
                        <span class="badge-gpu">Active Objects: {stats['active_objects']}</span>
                        <span class="badge-gpu">Unique IDs: {stats['unique_tracked_objects']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                time.sleep(0.01)  # Yield thread slightly for UI responsiveness
        finally:
            cap.release()
            stream_placeholder.empty()
            stats_placeholder.empty()


def main():
    """Main application orchestrator."""
    (
        app_mode,
        model_choice,
        tracker_choice,
        use_gpu,
        use_fp16,
        conf_thresh,
        iou_thresh,
    ) = render_sidebar()

    gpu_info = GPUManager.get_device_info()

    if app_mode == "📊 Dashboard & Diagnostics":
        render_dashboard_view(gpu_info)
    elif app_mode == "🖼️ Image Detection":
        detector = load_detector(model_choice, use_gpu, use_fp16)
        render_image_view(detector, conf_thresh, iou_thresh)
    elif app_mode == "🎬 Video Tracking":
        tracker = load_tracker(model_choice, tracker_choice, use_gpu, use_fp16)
        detector = load_detector(model_choice, use_gpu, use_fp16)
        render_video_view(tracker, detector, conf_thresh, iou_thresh)
    elif app_mode == "📹 Live Webcam":
        tracker = load_tracker(model_choice, tracker_choice, use_gpu, use_fp16)
        detector = load_detector(model_choice, use_gpu, use_fp16)
        render_webcam_view(tracker, detector, conf_thresh, iou_thresh)


if __name__ == "__main__":
    main()
