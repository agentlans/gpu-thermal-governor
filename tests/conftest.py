from __future__ import annotations

import types

import pytest


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSensor:
    """Returns queued temperatures; repeats the last one when exhausted."""

    def __init__(self, temps: list[float] | None = None) -> None:
        self.temps = list(temps or [50.0])
        self.closed = 0
        self.reads = 0

    def read_temperature(self) -> float:
        self.reads += 1
        return self.temps.pop(0) if len(self.temps) > 1 else self.temps[0]

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


class FakeNVMLError(Exception):
    pass


def make_fake_pynvml(
    *,
    temp: float = 55.0,
    init_fails: bool = False,
    handle_fails: bool = False,
    read_fails: bool = False,
) -> types.SimpleNamespace:
    calls = types.SimpleNamespace(init=0, shutdown=0)

    def init() -> None:
        calls.init += 1
        if init_fails:
            raise FakeNVMLError("driver not loaded")

    def get_handle(index: int) -> object:
        if handle_fails:
            raise FakeNVMLError("invalid index")
        return ("handle", index)

    def get_temp(handle: object, sensor: int) -> int:
        if read_fails:
            raise FakeNVMLError("gpu lost")
        return int(temp)

    def shutdown() -> None:
        calls.shutdown += 1

    return types.SimpleNamespace(
        NVMLError=FakeNVMLError,
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=init,
        nvmlShutdown=shutdown,
        nvmlDeviceGetHandleByIndex=get_handle,
        nvmlDeviceGetTemperature=get_temp,
        calls=calls,
    )
