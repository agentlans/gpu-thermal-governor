import math

import pytest

from gpu_thermal_governor import PIDController


def test_first_call_is_proportional_only(clock):
    pid = PIDController(0.1, 1.0, 1.0, clock=clock)
    assert pid.compute(65.0, 70.0) == pytest.approx(0.5)


def test_integral_and_derivative_terms(clock):
    pid = PIDController(0.0, 0.1, 0.5, output_limits=(0.0, 10.0), clock=clock)
    pid.compute(0.0, 1.0)  # error 1
    clock.advance(2.0)
    # error 3: integral = 3*2 = 6 -> 0.6; derivative = (3-1)/2 = 1 -> 0.5
    assert pid.compute(0.0, 3.0) == pytest.approx(0.6 + 0.5)


def test_output_clamped(clock):
    pid = PIDController(1.0, 0.0, 0.0, output_limits=(0.0, 1.5), clock=clock)
    assert pid.compute(0.0, 100.0) == 1.5
    assert pid.compute(0.0, -100.0) == 0.0


def test_integral_anti_windup(clock):
    pid = PIDController(
        0.0, 1.0, 0.0, output_limits=(0.0, 100.0), integral_limits=(-2.0, 2.0), clock=clock
    )
    pid.compute(0.0, 10.0)
    for _ in range(5):
        clock.advance(10.0)
        out = pid.compute(0.0, 10.0)
    assert pid.integral == 2.0
    assert out == pytest.approx(2.0)


def test_zero_dt_does_not_divide_by_zero(clock):
    pid = PIDController(0.0, 0.0, 1.0, output_limits=(0.0, 1e12), clock=clock)
    pid.compute(0.0, 1.0)
    assert math.isfinite(pid.compute(0.0, 2.0))


def test_reset_clears_state(clock):
    pid = PIDController(0.1, 1.0, 1.0, clock=clock)
    pid.compute(0.0, 5.0)
    clock.advance(1.0)
    pid.compute(0.0, 5.0)
    pid.reset()
    assert (pid.integral, pid.previous_error, pid.previous_time) == (0.0, 0.0, None)
    assert pid.compute(0.0, 5.0) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kp": -1, "ki": 0, "kd": 0},
        {"kp": 0, "ki": float("nan"), "kd": 0},
        {"kp": 0, "ki": 0, "kd": float("inf")},
        {"kp": 0, "ki": 0, "kd": 0, "output_limits": (2.0, 1.0)},
        {"kp": 0, "ki": 0, "kd": 0, "integral_limits": (1.0, -1.0)},
        {"kp": 0, "ki": 0, "kd": 0, "output_limits": (0.0, float("inf"))},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        PIDController(**kwargs)
