"""A small PID controller used as the throttle-sleep calculator."""

from __future__ import annotations

import math
import time
from typing import Callable, Optional, Tuple

Clock = Callable[[], float]


def _check_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


class PIDController:
    """Discrete PID controller with output clamping and integral anti-windup.

    The error is defined as ``measurement - setpoint`` (positive when the
    process variable is *above* the setpoint), so the output grows as the
    process gets hotter. This is the convention required by
    :class:`~gpu_thermal_governor.GPUController`, where the output is a sleep
    duration in seconds.

    Args:
        kp: Proportional gain (must be finite and non-negative).
        ki: Integral gain (must be finite and non-negative).
        kd: Derivative gain (must be finite and non-negative).
        output_limits: ``(min, max)`` clamp applied to the output.
        integral_limits: ``(min, max)`` clamp applied to the accumulated
            integral of the error (anti-windup), in error-seconds.
        clock: Monotonic time source returning seconds. Injectable for tests.

    Raises:
        ValueError: If a gain is negative/non-finite or a limit pair is
            invalid.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        output_limits: Tuple[float, float] = (0.0, 1.5),
        integral_limits: Tuple[float, float] = (-10.0, 10.0),
        clock: Clock = time.monotonic,
    ) -> None:
        for name, gain in (("kp", kp), ("ki", ki), ("kd", kd)):
            if _check_finite(name, gain) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {gain!r}")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.min_limit, self.max_limit = self._check_limits("output_limits", output_limits)
        self.min_integral, self.max_integral = self._check_limits(
            "integral_limits", integral_limits
        )
        self._clock = clock
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time: Optional[float] = None

    @staticmethod
    def _check_limits(name: str, limits: Tuple[float, float]) -> Tuple[float, float]:
        low, high = limits
        _check_finite(f"{name}[0]", low)
        _check_finite(f"{name}[1]", high)
        if low > high:
            raise ValueError(f"{name} minimum ({low}) exceeds maximum ({high})")
        return float(low), float(high)

    def reset(self) -> None:
        """Clear the integral and derivative history.

        The next call to :meth:`compute` behaves like a first call: it yields
        a proportional-only output because no time step is known yet.
        """
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None

    def compute(self, setpoint: float, measurement: float) -> float:
        """Return the clamped control output for one sample.

        Args:
            setpoint: Desired value of the process variable.
            measurement: Current (ideally filtered) process variable.

        Returns:
            The output, clamped to ``output_limits``.
        """
        now = self._clock()
        error = measurement - setpoint
        output = self.kp * error

        if self.previous_time is not None:
            dt = max(now - self.previous_time, 1e-6)
            self.integral = max(
                self.min_integral, min(self.max_integral, self.integral + error * dt)
            )
            output += self.ki * self.integral
            output += self.kd * (error - self.previous_error) / dt

        self.previous_error = error
        self.previous_time = now
        return max(self.min_limit, min(self.max_limit, output))
