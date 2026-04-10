from __future__ import annotations

import math
import time

import psutil


GB = 1024**3


class AppleUnifiedMemoryMonitor:
    """Collects system memory in a way that maps to Apple Silicon unified memory UX."""

    def __init__(self, total_gb_override: float | None = None) -> None:
        self.total_gb_override = total_gb_override

    def sample(self, training_pid: int | None = None) -> dict:
        vm = psutil.virtual_memory()
        total_gb = self.total_gb_override if self.total_gb_override else vm.total / GB
        used_gb = vm.used / GB
        percent = vm.percent

        result = {
            "ram_percent": round(percent, 2),
            "ram_used_gb": round(used_gb, 2),
            "ram_total_gb": round(total_gb, 2),
            "unified_memory_percent": round(percent, 2),
            "unified_memory_used_gb": round(used_gb, 2),
            "unified_memory_total_gb": round(total_gb, 2),
        }
        if training_pid is None:
            return result

        try:
            process = psutil.Process(training_pid)
            result["training_process_rss_gb"] = round(process.memory_info().rss / GB, 3)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            result["training_process_rss_gb"] = 0.0
        return result


class MockAppleGpuMonitor:
    """Temporary GPU monitor for UI-first implementation.

    Hook point: replace this with real Apple GPU telemetry when wiring mlx-tune.
    """

    def __init__(self) -> None:
        self.started_at = time.monotonic()

    def sample_utilization_percent(self) -> float:
        elapsed = time.monotonic() - self.started_at
        signal = 52 + 28 * math.sin(elapsed / 4.0)
        return round(max(8.0, min(signal, 96.0)), 2)


def build_gpu_monitor() -> MockAppleGpuMonitor:
    """Factory used by run_manager; replace here for real backend GPU integration."""
    return MockAppleGpuMonitor()
