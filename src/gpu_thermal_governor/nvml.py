"""Temperature sensing through NVIDIA's NVML library."""

from __future__ import annotations

import contextlib
from typing import Any, Protocol

from .exceptions import NVMLUnavailableError, SensorReadError


class TemperatureSensor(Protocol):
    """Anything that can report a GPU temperature in degrees Celsius."""

    def read_temperature(self) -> float:
        """Return the current temperature in °C."""
        ...

    def close(self) -> None:
        """Release any underlying resources. Must be safe to call twice."""
        ...


class NVMLSensor:
    """Reads the GPU core temperature of one device via ``pynvml``.

    ``pynvml`` is imported lazily so that the rest of the package can be
    imported (and tested) on machines without NVIDIA drivers.

    Args:
        device_index: NVML device index (as shown by ``nvidia-smi``).

    Raises:
        NVMLUnavailableError: If ``pynvml`` is missing, NVML cannot be
            initialised, or the device does not exist.
    """

    def __init__(self, device_index: int = 0) -> None:
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise ValueError(f"device_index must be a non-negative integer, got {device_index!r}")
        try:
            import pynvml
        except ImportError as exc:
            raise NVMLUnavailableError(
                "The 'pynvml' module is not installed. Install it with: pip install nvidia-ml-py"
            ) from exc

        self.device_index = device_index
        self._nvml: Any = pynvml
        self._handle: Any = None
        self._initialised = False
        try:
            pynvml.nvmlInit()
            self._initialised = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except pynvml.NVMLError as exc:
            self.close()
            raise NVMLUnavailableError(
                f"Failed to initialize NVML for GPU {device_index}: {exc}"
            ) from exc

    def read_temperature(self) -> float:
        """Return the GPU core temperature in °C.

        Raises:
            SensorReadError: If the sensor is closed or NVML reports an error.
        """
        if self._handle is None:
            raise SensorReadError("Sensor is closed")
        try:
            return float(
                self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU)
            )
        except self._nvml.NVMLError as exc:
            raise SensorReadError(
                f"Failed to read temperature of GPU {self.device_index}: {exc}"
            ) from exc

    def close(self) -> None:
        """Shut NVML down (idempotent)."""
        self._handle = None
        if self._initialised:
            self._initialised = False
            with contextlib.suppress(self._nvml.NVMLError):
                self._nvml.nvmlShutdown()

    def __enter__(self) -> NVMLSensor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
