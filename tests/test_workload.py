import sys
import threading
import types

import pytest

from gpu_thermal_governor import PyTorchWorkloadGenerator, WorkloadError


def fake_torch(*, available=True, devices=1, fail_on_randn=False):
    state = types.SimpleNamespace(matmuls=0, syncs=0, cache_cleared=0, ran=threading.Event())

    def randn(*size, device=None):
        if fail_on_randn:
            raise RuntimeError("out of memory")
        return object()

    def matmul(a, b, out=None):
        state.matmuls += 1
        state.ran.set()

    cuda = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: devices,
        synchronize=lambda device: setattr(state, "syncs", state.syncs + 1),
        empty_cache=lambda: setattr(state, "cache_cleared", state.cache_cleared + 1),
    )
    module = types.SimpleNamespace(
        device=lambda s: s,
        randn=randn,
        empty_like=lambda t: object(),
        matmul=matmul,
        cuda=cuda,
    )
    return module, state


def test_runs_and_stops_cleanly(monkeypatch):
    module, state = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", module)
    with PyTorchWorkloadGenerator(matrix_size=8, matmuls_per_cycle=2) as gen:
        assert state.ran.wait(2.0)
        assert gen.is_running
    assert not gen.is_running
    assert state.matmuls >= 2 and state.syncs >= 1 and state.cache_cleared == 1
    gen.raise_if_failed()


def test_throttle_sleep_validation_and_stop_interrupts_sleep(monkeypatch):
    module, state = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", module)
    gen = PyTorchWorkloadGenerator(matrix_size=8)
    gen.throttle_sleep = 60.0
    gen.start()
    assert state.ran.wait(2.0)
    gen.stop(timeout=5.0)  # must not wait the full 60 s
    assert not gen.is_running
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            gen.throttle_sleep = bad


def test_worker_failure_is_reported(monkeypatch):
    module, _ = fake_torch(fail_on_randn=True)
    monkeypatch.setitem(sys.modules, "torch", module)
    gen = PyTorchWorkloadGenerator(matrix_size=8)
    gen.start()
    gen._thread.join(2.0)
    with pytest.raises(WorkloadError, match="out of memory"):
        gen.raise_if_failed()
    gen.stop()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"available": False}, "No CUDA"),
        ({"devices": 1}, "not found"),
    ],
)
def test_start_preconditions(monkeypatch, kwargs, message):
    module, _ = fake_torch(**kwargs)
    monkeypatch.setitem(sys.modules, "torch", module)
    index = 3 if message == "not found" else 0
    with pytest.raises(WorkloadError, match=message):
        PyTorchWorkloadGenerator(index).start()


def test_missing_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(WorkloadError, match="PyTorch is required"):
        PyTorchWorkloadGenerator().start()


def test_double_start_rejected(monkeypatch):
    module, state = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", module)
    gen = PyTorchWorkloadGenerator(matrix_size=8)
    gen.start()
    try:
        with pytest.raises(WorkloadError, match="already running"):
            gen.start()
    finally:
        gen.stop()


@pytest.mark.parametrize(
    "kwargs", [{"device_index": -1}, {"matrix_size": 0}, {"matmuls_per_cycle": 0}]
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        PyTorchWorkloadGenerator(**kwargs)
