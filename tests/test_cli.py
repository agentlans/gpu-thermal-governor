import pytest

import gpu_thermal_governor.autotuner as autotuner
from gpu_thermal_governor import AutotuneError, PIDGains
from gpu_thermal_governor.autotuner import RelayAnalysis
from gpu_thermal_governor.cli import main


class StubTuner:
    result = PIDGains(0.1, 0.02, 0.003)
    error = None
    kwargs = None

    def __init__(self, device_index, verbose=False, workload=None):
        self.device_index = device_index
        self.last_analysis = RelayAnalysis(40.0, 1.5, 2.0)

    def run_relay_tuning(self, **kwargs):
        StubTuner.kwargs = kwargs
        if StubTuner.error:
            raise StubTuner.error
        return StubTuner.result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(autotuner, "GPUThrottleAutotuner", StubTuner)
    StubTuner.error = None
    return StubTuner


def test_success_prints_snippet(stub, capsys):
    assert main(["--device", "1", "--setpoint", "70", "--hysteresis", "1"]) == 0
    out = capsys.readouterr().out
    assert "GPUController(device_index=1, kp=0.1000, ki=0.0200, kd=0.0030)" in out
    assert stub.kwargs["setpoint"] == 70.0 and stub.kwargs["hysteresis"] == 1.0


def test_known_errors_give_exit_code_1(stub, capsys):
    stub.error = AutotuneError("nope")
    assert main([]) == 1
    assert "Error: nope" in capsys.readouterr().err


def test_value_error_exit_code(stub):
    stub.error = ValueError("bad")
    assert main([]) == 1


def test_keyboard_interrupt(stub):
    stub.error = KeyboardInterrupt()
    assert main([]) == 130


def test_version_and_bad_args(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    with pytest.raises(SystemExit) as exc:
        main(["--setpoint", "abc"])
    assert exc.value.code == 2
