"""Unit and integration tests for GPU detection and CUDA utilities."""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch
from utils.gpu_utils import GPUManager


def test_cuda_hardware_detection():
    """Verify PyTorch and GPUManager correctly identify NVIDIA CUDA availability."""
    info = GPUManager.get_device_info()
    assert isinstance(info, dict)
    assert "available" in info
    assert "device" in info
    assert "total_memory_gb" in info

    # If running on NVIDIA GPU hardware (as user specified: RTX 3050 6GB)
    if torch.cuda.is_available():
        assert info["available"] is True
        assert "cuda" in info["device"]
        assert info["total_memory_gb"] > 0
        assert "GeForce" in info["name"] or "RTX" in info["name"] or len(info["name"]) > 0


def test_device_selection():
    """Test device selection logic for CPU fallback and GPU prioritization."""
    # Automatic selection
    device = GPUManager.select_best_device(force_cpu=False)
    if torch.cuda.is_available():
        assert device == "0"
    else:
        assert device == "cpu"

    # Forced CPU selection
    forced_cpu_device = GPUManager.select_best_device(force_cpu=True)
    assert forced_cpu_device == "cpu"


def test_vram_cache_cleanup():
    """Verify clear_vram_cache executes without exception."""
    GPUManager.clear_vram_cache()
