import pytest

from conftest import FakeSensor
from gpu_thermal_governor import GPUController, SensorReadError, ThermalGovernorError


def make(temps, clock, **kwargs):
    sleeps = []
    sensor = FakeSensor(temps)
    gov = GPUController(
        sensor=sensor,
        clock=clock,
        sleep=sleeps.append,
        ema_alpha=kwargs.pop("ema_alpha", 1.0),
        **kwargs,
    )
    return gov, sensor, sleeps


def test_cool_gpu_never_sleeps(clock):
    gov, _, sleeps = make([50.0], clock)
    for _ in range(10):
        assert gov.step(threshold=65.0) == 50.0
        clock.advance(1.0)
    assert sleeps == [] and not gov.is_throttling and gov.last_sleep == 0.0


def test_grace_period_ignores_short_spike(clock):
    gov, _, sleeps = make([70.0, 70.0, 60.0], clock)
    gov.step(threshold=65.0, grace_period=5.0)
    clock.advance(2.0)
    gov.step(threshold=65.0, grace_period=5.0)
    assert sleeps == []
    clock.advance(2.0)
    gov.step(threshold=65.0, grace_period=5.0)  # cooled: timer resets
    clock.advance(10.0)
    gov.step(threshold=65.0, grace_period=5.0)
    assert sleeps == []


def test_sustained_overheat_throttles(clock):
    gov, _, sleeps = make([70.0], clock, kp=0.1, ki=0.0, kd=0.0)
    gov.step(threshold=65.0, grace_period=5.0)
    clock.advance(6.0)
    gov.step(threshold=65.0, grace_period=5.0)
    assert gov.is_throttling
    assert sleeps == [pytest.approx(0.5)]
    assert gov.last_sleep == pytest.approx(0.5)


def test_sleep_capped_by_output_limit(clock):
    gov, _, sleeps = make([100.0], clock, kp=1.0, output_limits=(0.0, 1.5))
    gov.step(threshold=65.0, grace_period=0.0)
    clock.advance(1.0)
    gov.step(threshold=65.0, grace_period=0.0)
    assert sleeps[-1] == 1.5


def test_pid_reset_after_cooling(clock):
    gov, _, _ = make([70.0, 70.0, 70.0, 60.0, 70.0], clock, kp=0.0, ki=1.0, kd=0.0)
    for _ in range(3):
        gov.step(threshold=65.0, grace_period=0.0)
        clock.advance(1.0)
    assert gov.pid.integral > 0
    gov.step(threshold=65.0, grace_period=0.0)
    assert gov.pid.integral == 0.0 and gov.pid.previous_time is None


def test_ema_filter(clock):
    gov, _, _ = make([50.0, 60.0], clock, ema_alpha=0.3)
    gov.step()
    assert gov.step() == pytest.approx(0.3 * 60 + 0.7 * 50)
    assert gov.temperature == pytest.approx(53.0)


def test_reset(clock):
    gov, _, _ = make([70.0], clock)
    gov.step()
    gov.reset()
    assert gov.temperature is None


def test_verbose_output_goes_to_stderr(clock, capsys):
    gov, _, _ = make([50.0], clock, verbose=True)
    gov.step()
    captured = capsys.readouterr()
    assert captured.out == "" and "Optimal" in captured.err


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ema_alpha": 0.0},
        {"ema_alpha": 1.5},
        {"ema_alpha": float("nan")},
        {"output_limits": (-1.0, 1.0)},
        {"kp": -1.0},
    ],
)
def test_invalid_constructor_arguments(clock, kwargs):
    with pytest.raises(ValueError):
        GPUController(sensor=FakeSensor(), clock=clock, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": float("nan")},
        {"grace_period": -1.0},
        {"grace_period": float("inf")},
    ],
)
def test_invalid_step_arguments(clock, kwargs):
    gov, sensor, _ = make([50.0], clock)
    with pytest.raises(ValueError):
        gov.step(**kwargs)
    assert sensor.reads == 0


def test_sensor_ownership_and_close(clock):
    sensor = FakeSensor()
    gov = GPUController(sensor=sensor, clock=clock)
    gov.close()
    gov.close()
    assert sensor.closed == 0  # injected sensors are not closed
    with pytest.raises(ThermalGovernorError):
        gov.step()


def test_owned_sensor_closed_once(clock, monkeypatch):
    import gpu_thermal_governor.controller as mod

    sensor = FakeSensor()
    monkeypatch.setattr(mod, "NVMLSensor", lambda index: sensor)
    with GPUController(device_index=2, clock=clock) as gov:
        gov.step()
    gov.close()
    assert sensor.closed == 1


def test_sensor_errors_propagate(clock):
    class Broken(FakeSensor):
        def read_temperature(self):
            raise SensorReadError("boom")

    gov = GPUController(sensor=Broken(), clock=clock)
    with pytest.raises(SensorReadError):
        gov.step()
