"""Thermal governor that throttles a workload by sleeping."""

from __future__ import annotations

import math
import sys
import time
from typing import Callable, Optional, Tuple

from .exceptions import ThermalGovernorError
from .nvml import NVMLSensor, TemperatureSensor
from .pid import Clock, PIDController

# Example gains produced by the relay autotuner on the original author's GPU.
# They are a starting point only: run ``gpu-thermal-autotune`` for your card.
DEFAULT_KP = 0.0109
DEFAULT_KI = 0.0073
DEFAULT_KD = 0.0041


class GPUController:
    """Thermal governor using PID-computed sleep throttling.

    Call :meth:`step` regularly from your compute loop (for example once per
    training iteration). Each call reads the GPU temperature, smooths it with
    an exponential moving average, and, if the temperature has stayed above
    ``threshold`` for longer than ``grace_period``, **blocks the calling
    thread** for a PID-computed number of seconds so the GPU can shed heat.

    Consumer NVIDIA drivers do not allow fan control through NVML, so the
    actuator here is idle time inserted into *your* loop, not the fan.

    This class is not thread-safe; use one instance per control loop.

    Args:
        device_index: NVML device index. Ignored when ``sensor`` is given.
        verbose: Print a one-line status (to ``stderr``) on every step.
        kp, ki, kd: PID gains, in seconds of sleep per °C of error.
        output_limits: ``(min, max)`` sleep in seconds. ``min`` must be >= 0.
        ema_alpha: Smoothing factor in ``(0, 1]`` for the temperature filter;
            larger values react faster.
        sensor: Optional temperature source. When omitted an
            :class:`~gpu_thermal_governor.NVMLSensor` is created and owned by
            the controller. An injected sensor is *not* closed by
            :meth:`close`.
        clock: Monotonic time source (seconds); injectable for tests.
        sleep: Blocking sleep function; injectable for tests.

    Raises:
        ValueError: On invalid gains, limits, or ``ema_alpha``.
        NVMLUnavailableError: If NVML cannot be initialised.
    """

    def __init__(
        self,
        device_index: int = 0,
        verbose: bool = False,
        kp: float = DEFAULT_KP,
        ki: float = DEFAULT_KI,
        kd: float = DEFAULT_KD,
        output_limits: Tuple[float, float] = (0.0, 1.5),
        *,
        ema_alpha: float = 0.3,
        sensor: Optional[TemperatureSensor] = None,
        clock: Clock = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (math.isfinite(ema_alpha) and 0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha!r}")
        if output_limits[0] < 0.0:
            raise ValueError("output_limits minimum must be >= 0 (it is a sleep duration)")

        self.device_index = device_index
        self.verbose = verbose
        self._alpha = float(ema_alpha)
        self._clock = clock
        self._sleep = sleep
        self.pid = PIDController(kp, ki, kd, output_limits=output_limits, clock=clock)

        self._filtered_temp: Optional[float] = None
        self._overheat_start_time: Optional[float] = None
        self._is_throttling = False
        self._last_sleep = 0.0
        self._closed = False

        self._owns_sensor = sensor is None
        self._sensor: TemperatureSensor = sensor if sensor is not None else NVMLSensor(device_index)

    # ------------------------------------------------------------------ state
    @property
    def temperature(self) -> Optional[float]:
        """Latest filtered temperature in °C, or ``None`` before the first step."""
        return self._filtered_temp

    @property
    def is_throttling(self) -> bool:
        """Whether the most recent :meth:`step` applied PID throttling."""
        return self._is_throttling

    @property
    def last_sleep(self) -> float:
        """Seconds slept during the most recent :meth:`step`."""
        return self._last_sleep

    def reset(self) -> None:
        """Forget the filtered temperature, overheat timer and PID history."""
        self._filtered_temp = None
        self._overheat_start_time = None
        self._is_throttling = False
        self._last_sleep = 0.0
        self.pid.reset()

    # ---------------------------------------------------------------- control
    def step(self, threshold: float = 65.0, grace_period: float = 5.0) -> float:
        """Run one control cycle.

        Args:
            threshold: Target temperature in °C that the governor tries not to
                exceed.
            grace_period: Seconds the temperature may stay above ``threshold``
                before throttling begins. Short spikes are ignored.

        Returns:
            The filtered temperature in °C.

        Raises:
            ValueError: If ``threshold`` is not finite or ``grace_period`` is
                negative or not finite.
            ThermalGovernorError: If the controller is closed.
            SensorReadError: If the temperature cannot be read.
        """
        if self._closed:
            raise ThermalGovernorError("GPUController is closed")
        if not math.isfinite(threshold):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
        if not (math.isfinite(grace_period) and grace_period >= 0.0):
            raise ValueError(f"grace_period must be a finite value >= 0, got {grace_period!r}")

        raw = self._sensor.read_temperature()
        if self._filtered_temp is None:
            self._filtered_temp = raw
        else:
            self._filtered_temp = self._alpha * raw + (1.0 - self._alpha) * self._filtered_temp
        filtered = self._filtered_temp

        now = self._clock()
        sleep_seconds = 0.0
        in_grace = False
        self._is_throttling = False

        if filtered > threshold:
            if self._overheat_start_time is None:
                self._overheat_start_time = now
            if now - self._overheat_start_time > grace_period:
                self._is_throttling = True
                sleep_seconds = self.pid.compute(setpoint=threshold, measurement=filtered)
            else:
                in_grace = True
        elif self._overheat_start_time is not None:
            # Back under the threshold: forget stale timer and PID history.
            self._overheat_start_time = None
            self.pid.reset()

        self._last_sleep = sleep_seconds
        if self.verbose:
            self._print_status(filtered, in_grace, sleep_seconds)
        if sleep_seconds > 0.0:
            self._sleep(sleep_seconds)
        return filtered

    def _print_status(self, temp: float, in_grace: bool, sleep_seconds: float) -> None:
        message = f"[Governor] Temp: {temp:.1f}°C"
        if in_grace:
            message += " | (Grace Period Active)"
        elif self._is_throttling:
            message += f" | Throttling Sleep: {sleep_seconds:.2f}s"
        else:
            message += " | Status: Optimal"
        print(f"\r{message:<65}", end="", flush=True, file=sys.stderr)

    # -------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Release the sensor if this controller created it (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._owns_sensor:
            self._sensor.close()

    def __enter__(self) -> GPUController:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
