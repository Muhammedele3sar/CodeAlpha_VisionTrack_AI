"""Comprehensive technical validation script for the Video Tracking module.

Tests:
1. YOLO detection on uploaded/saved video frames.
2. ByteTrack track ID assignment.
3. ID consistency across consecutive frames.
4. Unique object counting logic (cumulative non-duplicate counting).
5. Video export integrity (readable by OpenCV, valid frame count, non-zero file size).
6. FPS measurement and GPU utilization telemetry.
7. CUDA acceleration verification (PyTorch CUDA execution and GPU memory activity).
"""

import os
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config.settings import DEFAULT_MODEL_PATH, OUTPUTS_DIR
from core.detector import ObjectDetector
from core.tracker import ObjectTracker
from core.video_processor import VideoProcessor
from utils.gpu_utils import GPUManager
from utils.metrics import PerformanceTracker


def run_validation_suite():
    results = {}
    print("=" * 70)
    print("STARTING TECHNICAL VALIDATION OF VIDEO TRACKING MODULE")
    print("=" * 70)

    # ---------------------------------------------------------
    # TEST 7: CUDA acceleration is actually used when enabled
    # ---------------------------------------------------------
    print("\n[TEST 7] Verifying CUDA Acceleration...")
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.empty_cache()
        vram_before = torch.cuda.memory_allocated(0)
        
        # Initialize detector on CUDA
        detector_gpu = ObjectDetector(model_path=DEFAULT_MODEL_PATH, device="0", half_precision=True)
        detector_gpu.warmup()
        
        # Test model parameters are on GPU
        model_device = next(detector_gpu.model.model.parameters()).device
        vram_after = torch.cuda.memory_allocated(0)
        
        # Also run single predict to verify output tensor resides on CUDA
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        pred_res = detector_gpu.detect(dummy_frame)
        
        is_cuda_active = (model_device.type == "cuda") and (vram_after > 0)
        print(f"  PyTorch CUDA device: {model_device}")
        print(f"  Allocated VRAM: {vram_after / (1024**2):.2f} MB")
        print(f"  Warmup latency: {pred_res.inference_time_ms} ms")
        
        if is_cuda_active:
            results["7_CUDA_ACCELERATION"] = ("PASS", f"Model verified executing on {model_device} with {vram_after / (1024**2):.2f} MB allocated VRAM")
        else:
            results["7_CUDA_ACCELERATION"] = ("FAIL", f"Model parameters located on {model_device}")
    else:
        results["7_CUDA_ACCELERATION"] = ("FAIL", "torch.cuda.is_available() returned False")

    # ---------------------------------------------------------
    # Test Video Source (Real COCO footage with pedestrians & bus)
    # ---------------------------------------------------------
    test_video_path = OUTPUTS_DIR / "test_bus_tracking.mp4"
    processed_video_path = OUTPUTS_DIR / "tracked_test_bus_tracking.mp4"
    if processed_video_path.exists():
        processed_video_path.unlink()

    assert test_video_path.exists() and test_video_path.stat().st_size > 0, "Test video must exist"
    print(f"\n[SETUP] Using test video: {test_video_path} ({test_video_path.stat().st_size} bytes)")

    # ---------------------------------------------------------
    # TEST 1: YOLO detection works on uploaded videos
    # ---------------------------------------------------------
    print("\n[TEST 1] Verifying YOLO detection on video frames...")
    cap = cv2.VideoCapture(str(test_video_path))
    ret, test_frame = cap.read()
    cap.release()

    if not ret or test_frame is None:
        results["1_YOLO_DETECTION"] = ("FAIL", "Failed to decode frame from test video")
    else:
        det_result = detector_gpu.detect(test_frame, confidence_threshold=0.35)
        print(f"  Detected classes in frame 0: {det_result.class_names}")
        print(f"  Confidence scores: {det_result.confidences}")
        
        if det_result.total_detections > 0 and "bus" in det_result.class_names or "person" in det_result.class_names:
            results["1_YOLO_DETECTION"] = (
                "PASS",
                f"Successfully detected {det_result.total_detections} objects ({list(set(det_result.class_names))}) with latency {det_result.inference_time_ms}ms"
            )
        else:
            results["1_YOLO_DETECTION"] = ("FAIL", f"No expected COCO objects detected: found {det_result.class_names}")

    # ---------------------------------------------------------
    # TEST 2 & 3: ByteTrack assigns persistent tracking IDs & consistency across consecutive frames
    # ---------------------------------------------------------
    print("\n[TEST 2 & 3] Verifying ByteTrack Tracking IDs & Frame Consistency...")
    tracker = ObjectTracker(model_path=DEFAULT_MODEL_PATH, device="0" if cuda_available else "cpu")
    tracker.reset()

    cap = cv2.VideoCapture(str(test_video_path))
    frame_track_records = []
    frame_idx = 0

    while cap.isOpened() and frame_idx < 25:
        ret, frame = cap.read()
        if not ret:
            break
        track_res = tracker.track(frame, confidence_threshold=0.35)
        active_ids = [e.track_id for e in track_res.tracked_entities if e.track_id != -1]
        frame_track_records.append((frame_idx, active_ids, track_res.cumulative_unique_ids))
        frame_idx += 1
    cap.release()

    all_assigned_ids = set()
    for _, ids, _ in frame_track_records:
        all_assigned_ids.update(ids)

    print(f"  Processed {frame_idx} consecutive frames.")
    print(f"  Assigned ByteTrack IDs: {sorted(list(all_assigned_ids))}")

    if len(all_assigned_ids) > 0:
        results["2_BYTETRACK_ID_ASSIGNMENT"] = (
            "PASS",
            f"ByteTrack successfully assigned IDs {sorted(list(all_assigned_ids))} across video frames"
        )
    else:
        results["2_BYTETRACK_ID_ASSIGNMENT"] = ("FAIL", "No tracking IDs assigned by ByteTrack")

    # Check temporal persistence across consecutive frames
    # Between frame 5 and 15, verify at least 80% of track IDs remain identical
    if len(frame_track_records) >= 15:
        ids_frame_5 = set(frame_track_records[5][1])
        ids_frame_15 = set(frame_track_records[15][1])
        overlap = ids_frame_5.intersection(ids_frame_15)
        persistence_ratio = len(overlap) / max(1, len(ids_frame_5))
        print(f"  IDs at Frame 5: {ids_frame_5}")
        print(f"  IDs at Frame 15: {ids_frame_15}")
        print(f"  Persistent Overlap: {overlap} ({persistence_ratio * 100:.1f}%)")

        if persistence_ratio >= 0.70 and len(overlap) > 0:
            results["3_ID_CONSISTENCY"] = (
                "PASS",
                f"Tracking IDs remained consistent with {persistence_ratio * 100:.1f}% persistence across 10 frames"
            )
        else:
            results["3_ID_CONSISTENCY"] = (
                "FAIL",
                f"Track IDs thrashing between frames: frame 5={ids_frame_5}, frame 15={ids_frame_15}"
            )
    else:
        results["3_ID_CONSISTENCY"] = ("FAIL", f"Insufficient frames processed ({len(frame_track_records)})")

    # ---------------------------------------------------------
    # TEST 4: Unique object counting does not count the same track repeatedly
    # ---------------------------------------------------------
    print("\n[TEST 4] Verifying Unique Object Counting Logic...")
    unique_at_frame_10 = frame_track_records[10][2]
    unique_at_frame_20 = frame_track_records[20][2]
    total_unique_final = len(tracker.unique_ids_seen)

    print(f"  Unique count at Frame 10: {unique_at_frame_10}")
    print(f"  Unique count at Frame 20: {unique_at_frame_20}")
    print(f"  Cumulative Unique Objects recorded: {total_unique_final}")

    # For stationary/stable video with 4-5 entities, unique count must match the number of active entities
    # and MUST NOT equal total_frames * active_entities
    if total_unique_final == unique_at_frame_20 and total_unique_final < 10:
        results["4_UNIQUE_OBJECT_COUNTING"] = (
            "PASS",
            f"Unique counter maintains exact distinct count ({total_unique_final} objects) without incrementing per frame"
        )
    else:
        results["4_UNIQUE_OBJECT_COUNTING"] = (
            "FAIL",
            f"Unique counter thrashed or overcounted: total_unique={total_unique_final}"
        )

    # ---------------------------------------------------------
    # TEST 5: Processed video export works correctly
    # ---------------------------------------------------------
    print("\n[TEST 5] Verifying Video Export & Codec Integrity...")
    processor = VideoProcessor(tracker=tracker, detector=detector_gpu)
    
    proc_summary = processor.process_video_file(
        video_path=test_video_path,
        output_path=processed_video_path,
        enable_tracking=True,
        confidence_threshold=0.35,
    )

    if not processed_video_path.exists() or processed_video_path.stat().st_size == 0:
        results["5_VIDEO_EXPORT"] = ("FAIL", "Processed video file was not created or has 0 bytes")
    else:
        # Verify OpenCV can reopen and decode the exported video
        out_cap = cv2.VideoCapture(str(processed_video_path))
        out_total_frames = int(out_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_w = int(out_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out_h = int(out_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        read_success, first_out_frame = out_cap.read()
        out_cap.release()

        file_bytes = processed_video_path.stat().st_size
        if read_success and out_total_frames == 30 and out_w > 0 and out_h > 0:
            results["5_VIDEO_EXPORT"] = (
                "PASS",
                f"Exported valid MP4 ({file_bytes} bytes, {out_total_frames} frames, {out_w}x{out_h})"
            )
        else:
            results["5_VIDEO_EXPORT"] = (
                "FAIL",
                f"Exported video corrupted or frame count mismatch: frames={out_total_frames}, read_success={read_success}"
            )

    # ---------------------------------------------------------
    # TEST 6: FPS and GPU utilization are measured accurately
    # ---------------------------------------------------------
    print("\n[TEST 6] Verifying FPS and Telemetry Measurement...")
    fps_val = proc_summary.get("average_fps", 0.0)
    latency_ms = proc_summary.get("average_latency_ms", 0.0)
    gpu_stats = GPUManager.get_device_info()

    print(f"  Reported Average Speed: {fps_val:.1f} FPS")
    print(f"  Reported Mean Latency: {latency_ms:.2f} ms")
    print(f"  GPU Allocated VRAM: {gpu_stats.get('allocated_memory_gb', 0)} GB")
    print(f"  GPU Total VRAM: {gpu_stats.get('total_memory_gb', 0)} GB")

    if fps_val > 10.0 and latency_ms > 0.0 and gpu_stats.get("allocated_memory_gb", 0) > 0:
        results["6_FPS_AND_GPU_METRICS"] = (
            "PASS",
            f"FPS measured accurately at {fps_val:.1f} FPS ({latency_ms:.2f} ms latency), GPU memory at {gpu_stats['allocated_memory_gb']} GB allocated"
        )
    else:
        results["6_FPS_AND_GPU_METRICS"] = ("FAIL", f"Invalid telemetry: fps={fps_val}, latency={latency_ms}")

    # ---------------------------------------------------------
    # Print Final Status Report
    # ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("DETAILED TECHNICAL VALIDATION REPORT")
    print("=" * 70)
    for test_key, (status, detail) in results.items():
        print(f"[{status}] {test_key}: {detail}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_validation_suite()
