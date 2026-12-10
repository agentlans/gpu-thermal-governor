import math

import pytest

from conftest import FakeClock, FakeSensor
from gpu_thermal_governor import (
    AutotuneError,
    GPUThrottleAutotuner,
    PIDGains,
    SafetyLimitError,
    WorkloadError,
)
from gpu_thermal_governor.autotuner import (
    analyze_relay_oscillation,
    format_results,
    ziegler_nichols_pid,
)


class Plant:
    """Two cascaded first-order lags; equilibrium falls linearly with sleep."""

    def __init__(self, clock, workload, start=35.0, hot=90.0, cold=40.0, tau=10.0):
        self.clock, self.workload = clock, workload
        self.x1 = self.x2 = start
        self.hot, self.cold, self.tau = hot, cold, tau
        self.max_seen = start

    def read_temperature(self):
        return round(self.x2)

    def close(self):
        pass

    def sleep(self, seconds):
        self.clock.advance(seconds)
        eq = self.cold + (self.hot - self.cold) * (1.0 - self.workload.throttle_sleep / 0.4)
        self.x1 += (eq - self.x1) / self.tau * seconds
        self.x2 += (self.x1 - self.x2) / self.tau * seconds
        self.max_seen = max(self.max_seen, self.x2)


class FakeWorkload:
    def __init__(self):
        self.throttle_sleep = 0.0
        self.started = self.stopped = 0
        self.fail = None

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def raise_if_failed(self):
        if self.fail:
            raise self.fail


def make(**plant_kwargs):
    clock, workload = FakeClock(), FakeWorkload()
    plant = Plant(clock, workload, **plant_kwargs)
    tuner = GPUThrottleAutotuner(sensor=plant, workload=workload, clock=clock, sleep=plant.sleep)
    return tuner, plant, workload


def test_ziegler_nichols_formulas():
    gains = ziegler_nichols_pid(2.0, 10.0)
    assert gains == PIDGains(kp=1.2, ki=0.24, kd=1.5)
    kp, ki, kd = gains  # tuple-compatible
    assert (kp, ki, kd) == (1.2, 0.24, 1.5)


def test_analysis_known_square_wave():
    # switches every 5 s -> period (same-direction) 10 s; amplitude 2 degC.
    switches = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    samples = [(float(t), 63.0 + 4.0 * ((t // 5) % 2)) for t in range(0, 31)]
    result = analyze_relay_oscillation(samples, switches, 0.2)
    assert result.ultimate_period == pytest.approx(10.0)
    assert result.temperature_amplitude == pytest.approx(2.0)
    assert result.ultimate_gain == pytest.approx(4 * 0.2 / (math.pi * 2.0))


def test_analysis_rejects_bad_data():
    with pytest.raises(AutotuneError):
        analyze_relay_oscillation([(0.0, 60.0)], [0.0, 1.0, 2.0], 0.2)
    with pytest.raises(AutotuneError, match="zero temperature"):
        analyze_relay_oscillation([(float(t), 60.0) for t in range(20)], [0, 2, 4, 6, 8], 0.2)
    with pytest.raises(AutotuneError):
        analyze_relay_oscillation([(0.0, 60.0)], [0.0, 1.0, 2.0, 3.0], 0.0)


def test_full_run_on_simulated_plant():
    tuner, plant, workload = make()
    gains = tuner.run_relay_tuning(setpoint=65.0, max_duration=2000.0)
    assert workload.started == 1 and workload.stopped >= 1
    assert all(v > 0 and math.isfinite(v) for v in gains)
    analysis = tuner.last_analysis
    assert analysis is not None and analysis.ultimate_period > 0
    assert gains == ziegler_nichols_pid(analysis.ultimate_gain, analysis.ultimate_period)
    assert plant.max_seen < 86.0
    assert "Recommended Kp" in format_results(analysis, gains)


def test_safety_limit_aborts_and_stops_workload():
    tuner, _, workload = make(hot=200.0, tau=2.0)
    with pytest.raises(SafetyLimitError):
        # setpoint far above anything reachable before the limit
        tuner.run_relay_tuning(setpoint=80.0, safety_limit=86.0, max_duration=500.0)
    assert workload.stopped >= 1
    assert workload.throttle_sleep == 0.4


def test_too_cool_gpu_fails_with_hint():
    tuner, _, workload = make(hot=50.0, cold=40.0)
    with pytest.raises(AutotuneError, match="lower setpoint"):
        tuner.run_relay_tuning(setpoint=75.0, max_duration=60.0)
    assert workload.stopped >= 1


def test_workload_failure_propagates():
    tuner, _, workload = make()
    workload.fail = WorkloadError("cuda exploded")
    with pytest.raises(WorkloadError, match="cuda exploded"):
        tuner.run_relay_tuning(setpoint=65.0, max_duration=100.0)
    assert workload.stopped >= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"setpoint": float("nan")},
        {"setpoint": 90.0, "safety_limit": 86.0},
        {"low_sleep": 0.5, "high_sleep": 0.4},
        {"low_sleep": -0.1},
        {"hysteresis": -1.0},
        {"sample_interval": 0.0},
        {"max_duration": 0.0},
        {"required_switches": 3},
    ],
)
def test_invalid_arguments_start_nothing(kwargs):
    tuner, _, workload = make()
    with pytest.raises(ValueError):
        tuner.run_relay_tuning(**kwargs)
    assert workload.started == 0


def test_close_semantics():
    clock, workload = FakeClock(), FakeWorkload()
    sensor = FakeSensor()
    with GPUThrottleAutotuner(sensor=sensor, workload=workload, clock=clock):
        pass
    assert workload.stopped == 1 and sensor.closed == 0  # injected sensor not closed


def test_owned_sensor_closed(monkeypatch):
    import gpu_thermal_governor.autotuner as mod

    sensor = FakeSensor()
    monkeypatch.setattr(mod, "NVMLSensor", lambda index: sensor)
    with GPUThrottleAutotuner(workload=FakeWorkload()):
        pass
    assert sensor.closed == 1
