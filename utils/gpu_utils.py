"""GPU Hardware Detection and Memory Management Utilities."""

from typing import Dict, Any, Tuple
import torch


class GPUManager:
    """Manages GPU resource inspection, CUDA allocation, and VRAM monitoring."""

    @staticmethod
    def get_device_info() -> Dict[str, Any]:
        """Detect and return detailed information on available computational devices.
        
        Returns:
            Dict containing device name, CUDA availability, capability, and memory stats.
        """
        cuda_available: bool = torch.cuda.is_available()

        if not cuda_available:
            return {
                "available": False,
                "device": "cpu",
                "name": "CPU",
                "device_count": 0,
                "total_memory_gb": 0.0,
                "allocated_memory_gb": 0.0,
                "reserved_memory_gb": 0.0,
                "free_memory_gb": 0.0,
                "compute_capability": "N/A",
                "cuda_version": torch.version.cuda or "N/A",
            }

        device_index = 0
        device_properties = torch.cuda.get_device_properties(device_index)
        total_memory = device_properties.total_memory / (1024**3)
        allocated_memory = torch.cuda.memory_allocated(device_index) / (1024**3)
        reserved_memory = torch.cuda.memory_reserved(device_index) / (1024**3)
        free_memory = total_memory - reserved_memory

        return {
            "available": True,
            "device": f"cuda:{device_index}",
            "name": device_properties.name,
            "device_count": torch.cuda.device_count(),
            "total_memory_gb": round(total_memory, 2),
            "allocated_memory_gb": round(allocated_memory, 2),
            "reserved_memory_gb": round(reserved_memory, 2),
            "free_memory_gb": round(free_memory, 2),
            "compute_capability": f"{device_properties.major}.{device_properties.minor}",
            "cuda_version": torch.version.cuda or "N/A",
        }

    @staticmethod
    def select_best_device(force_cpu: bool = False) -> str:
        """Select the optimal execution device based on hardware and user preference.

        Args:
            force_cpu: If True, forces CPU usage even when CUDA is present.

        Returns:
            Device string: '0' or 'cuda:0' or 'cpu'.
        """
        if force_cpu or not torch.cuda.is_available():
            return "cpu"
        return "0"

    @staticmethod
    def clear_vram_cache() -> None:
        """Explicitly clear CUDA cache to release unreferenced GPU tensors."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
