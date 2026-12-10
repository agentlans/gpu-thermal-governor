# Changelog

## 0.1.0 — Unreleased

First packaged version, created from the original standalone scripts
(`gpu_controller.py`, `gpu_autotuner_pytorch.py`). No prior release history exists.

### Added
- Installable `gpu_thermal_governor` package (`src/` layout, typed, `py.typed`).
- `gpu-thermal-autotune` console script and `python -m gpu_thermal_governor`.
- `NVMLSensor`/`TemperatureSensor`, custom exceptions (all `RuntimeError` subclasses),
  `PIDGains`, `RelayAnalysis`, `GPUController.reset()/close()` and read-only state properties.
- Test suite using fake sensors, clocks, `pynvml` and `torch`; no GPU needed.

### Changed (behaviour — please review when migrating)
- Python requirement is now **>= 3.9** (the old code used `tuple[float, float]` at runtime,
  which already failed on the documented 3.8).
- `torch` is optional (`pip install "gpu-thermal-governor[torch]"`); only needed for the autotuner.
- Timing uses `time.monotonic()` instead of `time.time()`.
- `GPUController.step()` sleeps whenever throttling and the PID output is > 0 (before: only
  when > 0.05 s). Nothing is slept while the GPU is below the threshold.
- The PID is reset when the temperature falls back under the threshold, and its first call
  after a reset is proportional-only (before: stale integral/derivative and a large first `dt`).
- Gains must be finite and non-negative; `output_limits` minimum must be >= 0.
- Verbose output goes to `stderr` and is off by default in the autotuner (it was always printed).
- The `GPUController` docstring no longer claims to be "non-blocking": `step()` blocks by design.
- NVML is shut down by `close()` (idempotent), also when initialisation fails part-way.
- Autotuner: relay now has hysteresis (default 0.5 °C), the first switch is discarded as warm-up
  (7 switches are collected instead of 6), amplitude uses a time window rather than assuming
  1 Hz sampling, `torch.cuda.synchronize` replaces the private `torch._C._cuda_synchronize`,
  workload failures are raised instead of printed, and the safety limit is configurable.
- The CLI prints a `GPUController(...)` snippet instead of a `PIDController(...)` line.

### Fixed
- Removed `typing` misuse that broke import on Python 3.8, a stale-`dt` PID bug, and a
  swallowed workload exception that let the autotuner run on without load.
