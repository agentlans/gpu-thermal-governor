"""Command-line interface for the relay autotuner."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from ._version import __version__
from .exceptions import ThermalGovernorError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-thermal-autotune",
        description=(
            "Find PID gains for GPUController by running a relay-feedback test. "
            "WARNING: this runs the GPU at full load until it reaches the setpoint."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--device", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument(
        "--setpoint",
        type=float,
        default=65.0,
        help="temperature in °C to oscillate around (default: 65.0)",
    )
    parser.add_argument(
        "--max-duration", type=float, default=300.0, help="time limit in seconds (default: 300)"
    )
    parser.add_argument(
        "--safety-limit",
        type=float,
        default=86.0,
        help="abort if the GPU exceeds this temperature in °C (default: 86)",
    )
    parser.add_argument(
        "--hysteresis", type=float, default=0.5, help="relay dead band in °C (default: 0.5)"
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=6144,
        help="edge length of the matmul workload (default: 6144, ~450 MB)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)

    from .autotuner import GPUThrottleAutotuner, format_results
    from .workload import PyTorchWorkloadGenerator

    try:
        workload = PyTorchWorkloadGenerator(args.device, matrix_size=args.matrix_size)
        with GPUThrottleAutotuner(args.device, verbose=True, workload=workload) as tuner:
            gains = tuner.run_relay_tuning(
                setpoint=args.setpoint,
                max_duration=args.max_duration,
                hysteresis=args.hysteresis,
                safety_limit=args.safety_limit,
            )
            analysis = tuner.last_analysis
    except (ThermalGovernorError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    if analysis is not None:
        print(format_results(analysis, gains))
    print("\nUse these gains with the controller:")
    print(
        f"GPUController(device_index={args.device}, "
        f"kp={gains.kp:.4f}, ki={gains.ki:.4f}, kd={gains.kd:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
