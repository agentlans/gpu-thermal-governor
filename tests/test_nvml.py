import sys

import pytest

from conftest import make_fake_pynvml
from gpu_thermal_governor import NVMLSensor, NVMLUnavailableError, SensorReadError


def install(monkeypatch, **kwargs):
    fake = make_fake_pynvml(**kwargs)
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    return fake


def test_reads_temperature_and_shuts_down_once(monkeypatch):
    fake = install(monkeypatch, temp=61)
    with NVMLSensor(1) as sensor:
        assert sensor.read_temperature() == 61.0
    sensor.close()
    assert fake.calls.init == 1 and fake.calls.shutdown == 1
    with pytest.raises(SensorReadError):
        sensor.read_temperature()


def test_init_failure(monkeypatch):
    fake = install(monkeypatch, init_fails=True)
    with pytest.raises(NVMLUnavailableError, match="driver not loaded"):
        NVMLSensor(0)
    assert fake.calls.shutdown == 0


def test_bad_device_shuts_nvml_down(monkeypatch):
    fake = install(monkeypatch, handle_fails=True)
    with pytest.raises(NVMLUnavailableError):
        NVMLSensor(9)
    assert fake.calls.shutdown == 1


def test_read_failure_wrapped(monkeypatch):
    install(monkeypatch, read_fails=True)
    with NVMLSensor() as sensor, pytest.raises(SensorReadError, match="gpu lost"):
        sensor.read_temperature()


def test_missing_pynvml(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` fail
    with pytest.raises(NVMLUnavailableError, match="nvidia-ml-py"):
        NVMLSensor()


@pytest.mark.parametrize("index", [-1, 1.5, True, "0"])
def test_invalid_index(monkeypatch, index):
    install(monkeypatch)
    with pytest.raises(ValueError):
        NVMLSensor(index)
