"""Relay-feedback (Åström–Hägglund) autotuner for the throttle PID gains."""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Protocol, Sequence, Tuple

from .exceptions import AutotuneError, SafetyLimitError
from .nvml import NVMLSensor, TemperatureSensor
from .workload import PyTorchWorkloadGenerator

logger = logging.getLogger(__name__)

Sample = Tuple[float, float]  # (seconds since start, temperature in °C)


class PIDGains(NamedTuple):
    """PID gains, in seconds of sleep per °C (``kp``), per °C·s (``ki``), per °C/s (``kd``)."""

    kp: float
    ki: float
    kd: float


@dataclass(frozen=True)
class RelayAnalysis:
    """Plant characteristics identified from a relay experiment."""

    ultimate_period: float  #: Tu, seconds
    ultimate_gain: float  #: Ku, seconds of sleep per °C
    temperature_amplitude: float  #: half peak-to-peak oscillation, °C


class Workload(Protocol):
    """The workload interface the autotuner needs (see ``PyTorchWorkloadGenerator``)."""

    throttle_sleep: float

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def raise_if_failed(self) -> None: ...


def ziegler_nichols_pid(ultimate_gain: float, ultimate_period: float) -> PIDGains:
    """Classic Ziegler–Nichols PID rules.

    ``Kp = 0.6 Ku``, ``Ki = 1.2 Ku / Tu``, ``Kd = 0.075 Ku Tu``.
    """
    ku, tu = ultimate_gain, ultimate_period
    return PIDGains(kp=0.6 * ku, ki=1.2 * ku / tu, kd=0.075 * ku * tu)


def analyze_relay_oscillation(
    samples: Sequence[Sample],
    switch_times: Sequence[float],
    relay_amplitude: float,
) -> RelayAnalysis:
    """Estimate the ultimate period and gain from relay-experiment data.

    The first switch is treated as part of the warm-up transient and is
    discarded. Each oscillation period is measured between switches of the
    same direction (two switches apart) and averaged. The ultimate gain
    follows from the describing-function approximation
    ``Ku = 4 d / (pi a)`` where ``d`` is the relay amplitude and ``a`` the
    measured temperature amplitude over the last two periods.

    Args:
        samples: ``(time, temperature)`` pairs, in chronological order.
        switch_times: Times at which the relay output switched.
        relay_amplitude: ``d``, half the difference between the relay's two
            output levels (seconds of sleep).

    Raises:
        AutotuneError: If there is not enough data or no oscillation.
    """
    usable = list(switch_times[1:])
    if len(usable) < 3:
        raise AutotuneError("Not enough relay switches to measure an oscillation period")
    if relay_amplitude <= 0.0 or not samples:
        raise AutotuneError("Invalid relay amplitude or no temperature samples")

    periods = [usable[i] - usable[i - 2] for i in range(2, len(usable))]
    tu = sum(periods) / len(periods)
    if tu <= 0.0:
        raise AutotuneError("Measured oscillation period is not positive")

    window_start = samples[-1][0] - 2.0 * tu
    recent = [temp for t, temp in samples if t >= window_start]
    amplitude = (max(recent) - min(recent)) / 2.0
    if amplitude <= 0.0:
        raise AutotuneError("Amplitude calculation error: zero temperature variation detected")

    ku = 4.0 * relay_amplitude / (math.pi * amplitude)
    return RelayAnalysis(ultimate_period=tu, ultimate_gain=ku, temperature_amplitude=amplitude)


def format_results(analysis: RelayAnalysis, gains: PIDGains) -> str:
    """Human-readable summary of an autotune run."""
    bar = "=" * 50
    return "\n".join(
        [
            bar,
            " THREAD-THROTTLE AUTOTUNE RESULTS (Ziegler-Nichols)",
            bar,
            f" Ultimate Period (Tu): {analysis.ultimate_period:.2f} seconds",
            f" Ultimate Gain (Ku):   {analysis.ultimate_gain:.4f}",
            "-" * 50,
            f" Recommended Kp:       {gains.kp:.4f}",
            f" Recommended Ki:       {gains.ki:.4f}",
            f" Recommended Kd:       {gains.kd:.4f}",
            bar,
        ]
    )


class GPUThrottleAutotuner:
    """Discovers PID gains for :class:`~gpu_thermal_governor.GPUController`.

    The autotuner runs a heavy PyTorch workload and toggles its sleep between
    two levels whenever the temperature crosses the setpoint (a relay with
    hysteresis). The resulting temperature oscillation reveals the thermal
    dynamics, from which Ziegler–Nichols gains are derived.

    .. warning::
       The test deliberately drives the GPU at full load until it reaches the
       setpoint. Make sure cooling is working and that nothing else is
       critical on the device. A safety limit aborts the run if exceeded.

    Args:
        device_index: NVML/CUDA device index.
        verbose: Print live progress (to ``stderr``).
        sensor: Optional temperature source (a :class:`NVMLSensor` is created
            and owned otherwise).
        workload: Optional workload (a :class:`PyTorchWorkloadGenerator` is
            created otherwise).
        clock: Monotonic time source; injectable for tests.
        sleep: Blocking sleep; injectable for tests.
    """

    def __init__(
        self,
        device_index: int = 0,
        verbose: bool = False,
        *,
        sensor: Optional[TemperatureSensor] = None,
        workload: Optional[Workload] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.device_index = device_index
        self.verbose = verbose
        self._clock = clock
        self._sleep = sleep
        self._owns_sensor = sensor is None
        self._sensor: TemperatureSensor = sensor if sensor is not None else NVMLSensor(device_index)
        self.workload: Workload = (
            workload if workload is not None else PyTorchWorkloadGenerator(device_index)
        )
        self.last_analysis: Optional[RelayAnalysis] = None

    def run_relay_tuning(
        self,
        setpoint: float = 75.0,
        max_duration: float = 300.0,
        *,
        low_sleep: float = 0.0,
        high_sleep: float = 0.4,
        hysteresis: float = 0.5,
        sample_interval: float = 1.0,
        safety_limit: float = 86.0,
        required_switches: int = 7,
    ) -> PIDGains:
        """Run the relay experiment and return Ziegler–Nichols PID gains.

        Args:
            setpoint: Temperature (°C) around which the GPU is made to oscillate.
                Pick a value your GPU can actually reach under full load.
            max_duration: Give up after this many seconds.
            low_sleep: Workload sleep while heating (seconds).
            high_sleep: Workload sleep while cooling (seconds).
            hysteresis: Dead band (°C) around the setpoint that rejects sensor
                noise: the relay switches at ``setpoint ± hysteresis``.
            sample_interval: Seconds between temperature samples.
            safety_limit: Abort if the temperature exceeds this (°C).
            required_switches: Relay switches to collect (the first is
                discarded as warm-up). Must be at least 4.

        Returns:
            :class:`PIDGains`; also unpackable as ``kp, ki, kd = ...``. The
            underlying ultimate period/gain are kept in :attr:`last_analysis`.

        Raises:
            ValueError: For inconsistent arguments.
            SafetyLimitError: If ``safety_limit`` is exceeded.
            WorkloadError: If the background workload fails.
            AutotuneError: If too few oscillations were observed in time.
        """
        if not (math.isfinite(setpoint) and math.isfinite(safety_limit)):
            raise ValueError("setpoint and safety_limit must be finite")
        if setpoint + hysteresis >= safety_limit:
            raise ValueError("setpoint plus hysteresis must be below safety_limit")
        if not (0.0 <= low_sleep < high_sleep):
            raise ValueError("require 0 <= low_sleep < high_sleep")
        if hysteresis < 0.0 or sample_interval <= 0.0 or max_duration <= 0.0:
            raise ValueError("hysteresis >= 0, sample_interval > 0 and max_duration > 0 required")
        if required_switches < 4:
            raise ValueError("required_switches must be at least 4")

        self._log(
            f"[Autotuner] Starting relay test on GPU {self.device_index} (target {setpoint}°C)",
            newline=True,
        )
        samples: List[Sample] = []
        switches: List[float] = []

        self.workload.throttle_sleep = low_sleep
        self.workload.start()
        try:
            start = self._clock()
            temp = self._sensor.read_temperature()
            heating = temp < setpoint
            self.workload.throttle_sleep = low_sleep if heating else high_sleep

            while True:
                elapsed = self._clock() - start
                if elapsed >= max_duration:
                    break
                self.workload.raise_if_failed()

                temp = self._sensor.read_temperature()
                samples.append((elapsed, temp))
                if temp > safety_limit:
                    self.workload.throttle_sleep = high_sleep
                    raise SafetyLimitError(
                        f"Temperature reached {temp:.0f}°C (limit {safety_limit:.0f}°C); "
                        "autotune aborted."
                    )

                if heating and temp > setpoint + hysteresis:
                    heating = False
                    switches.append(elapsed)
                elif not heating and temp < setpoint - hysteresis:
                    heating = True
                    switches.append(elapsed)
                self.workload.throttle_sleep = low_sleep if heating else high_sleep

                self._log(
                    f"[Relay Test] Temp: {temp:.1f}°C | "
                    f"Workload Sleep: {self.workload.throttle_sleep:.2f}s | "
                    f"Switches: {len(switches)}   "
                )
                if len(switches) >= required_switches:
                    break
                self._sleep(sample_interval)
        finally:
            self.workload.stop()
            if self.verbose:
                print(file=sys.stderr)

        if len(switches) < required_switches:
            raise AutotuneError(
                f"Not enough thermal oscillations captured ({len(switches)}/{required_switches}). "
                "Try a lower setpoint if your GPU runs cool, or increase max_duration."
            )

        analysis = analyze_relay_oscillation(samples, switches, (high_sleep - low_sleep) / 2.0)
        self.last_analysis = analysis
        gains = ziegler_nichols_pid(analysis.ultimate_gain, analysis.ultimate_period)
        logger.info("Autotune finished: %s -> %s", analysis, gains)
        return gains

    def _log(self, message: str, newline: bool = False) -> None:
        if self.verbose:
            if newline:
                print(message, file=sys.stderr)
            else:
                print(f"\r{message}", end="", flush=True, file=sys.stderr)

    def close(self) -> None:
        """Stop the workload and release the sensor if owned (idempotent)."""
        self.workload.stop()
        if self._owns_sensor:
            self._sensor.close()

    def __enter__(self) -> GPUThrottleAutotuner:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


if __name__ == "__main__":
    from .cli import main

    raise SystemExit(main())
