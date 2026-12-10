"""Exception hierarchy for :mod:`gpu_thermal_governor`.

All exceptions derive from :class:`RuntimeError`, which is what the original
scripts raised, so existing ``except RuntimeError`` handlers keep working.
"""

from __future__ import annotations


class ThermalGovernorError(RuntimeError):
    """Base class for all errors raised by this package."""


class NVMLUnavailableError(ThermalGovernorError):
    """NVML could not be imported, initialised, or bound to the requested GPU."""


class SensorReadError(ThermalGovernorError):
    """A temperature reading could not be obtained from the GPU."""


class WorkloadError(ThermalGovernorError):
    """The background PyTorch workload failed or could not be started."""


class AutotuneError(ThermalGovernorError):
    """The relay autotuning procedure could not produce usable gains."""


class SafetyLimitError(AutotuneError):
    """The GPU reached the autotuner's safety temperature limit."""
