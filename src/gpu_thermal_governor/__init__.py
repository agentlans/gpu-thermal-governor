"""GPU Adaptive Thermal Governor.

A PID-based thermal governor that keeps NVIDIA GPUs under a target temperature
by inserting sleep time into a compute loop, plus a relay autotuner that finds
suitable PID gains.

``GPUController`` and ``PIDController`` are importable without PyTorch. The
autotuner classes are loaded lazily on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .controller import GPUController
from .exceptions import (
    AutotuneError,
    NVMLUnavailableError,
    SafetyLimitError,
    SensorReadError,
    ThermalGovernorError,
    WorkloadError,
)
from .nvml import NVMLSensor, TemperatureSensor
from .pid import PIDController

if TYPE_CHECKING:
    from .autotuner import GPUThrottleAutotuner, PIDGains, RelayAnalysis
    from .workload import PyTorchWorkloadGenerator

_LAZY = {
    "GPUThrottleAutotuner": "autotuner",
    "PIDGains": "autotuner",
    "RelayAnalysis": "autotuner",
    "PyTorchWorkloadGenerator": "workload",
}

__all__ = [
    "AutotuneError",
    "GPUController",
    "GPUThrottleAutotuner",
    "NVMLSensor",
    "NVMLUnavailableError",
    "PIDController",
    "PIDGains",
    "PyTorchWorkloadGenerator",
    "RelayAnalysis",
    "SafetyLimitError",
    "SensorReadError",
    "TemperatureSensor",
    "ThermalGovernorError",
    "WorkloadError",
    "__version__",
]


def __getattr__(name: str) -> Any:
    # Lazy loading keeps ``python -m gpu_thermal_governor.autotuner`` free of
    # runpy double-import warnings and avoids importing heavy modules early.
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)
