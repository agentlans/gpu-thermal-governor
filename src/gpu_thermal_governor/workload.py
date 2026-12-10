"""Background PyTorch matrix-multiplication workload used to heat a GPU."""

from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any, Optional

from .exceptions import WorkloadError

logger = logging.getLogger(__name__)


class PyTorchWorkloadGenerator:
    """Runs continuous matmuls on a CUDA device in a background thread.

    ``torch`` is imported lazily in :meth:`start`, so importing this module
    does not require PyTorch.

    The load can be reduced at runtime by setting :attr:`throttle_sleep`, the
    idle time inserted after every batch of ``matmuls_per_cycle`` multiplies.

    Args:
        device_index: CUDA device index.
        matrix_size: Edge length of the square float32 matrices. The default
            allocates roughly 450 MB on the device.
        matmuls_per_cycle: Matmuls queued between synchronisation points.

    Raises:
        ValueError: On non-positive sizes or a negative device index.
    """

    def __init__(
        self,
        device_index: int = 0,
        matrix_size: int = 6144,
        matmuls_per_cycle: int = 5,
    ) -> None:
        if device_index < 0:
            raise ValueError("device_index must be >= 0")
        if matrix_size <= 0 or matmuls_per_cycle <= 0:
            raise ValueError("matrix_size and matmuls_per_cycle must be positive")
        self.device_index = device_index
        self.matrix_size = matrix_size
        self.matmuls_per_cycle = matmuls_per_cycle
        self._stop_event = threading.Event()
        self._throttle_sleep = 0.0
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    @property
    def throttle_sleep(self) -> float:
        """Idle seconds inserted after each batch of matmuls (>= 0)."""
        return self._throttle_sleep

    @throttle_sleep.setter
    def throttle_sleep(self, seconds: float) -> None:
        if not seconds >= 0.0:
            raise ValueError(f"throttle_sleep must be >= 0, got {seconds!r}")
        self._throttle_sleep = float(seconds)

    @property
    def is_running(self) -> bool:
        """Whether the worker thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def raise_if_failed(self) -> None:
        """Raise :class:`WorkloadError` if the worker thread died with an error."""
        if self._error is not None:
            raise WorkloadError(f"PyTorch workload failed: {self._error}") from self._error

    def _workload_loop(self, torch: Any) -> None:
        a = b = c = None
        try:
            device = torch.device(f"cuda:{self.device_index}")
            size = self.matrix_size
            a = torch.randn(size, size, device=device)
            b = torch.randn(size, size, device=device)
            c = torch.empty_like(a)
            while not self._stop_event.is_set():
                for _ in range(self.matmuls_per_cycle):
                    torch.matmul(a, b, out=c)
                torch.cuda.synchronize(device)
                delay = self._throttle_sleep
                if delay > 0.0:
                    # Event.wait lets stop() interrupt a long sleep immediately.
                    self._stop_event.wait(delay)
        except BaseException as exc:  # reported to the controlling thread
            self._error = exc
            logger.error("PyTorch workload failed: %s", exc)
        finally:
            del a, b, c
            with contextlib.suppress(Exception):  # best-effort cleanup
                torch.cuda.empty_cache()

    def start(self) -> None:
        """Start the workload thread.

        Raises:
            WorkloadError: If PyTorch is missing, CUDA is unavailable, the
                device index is invalid, or the workload is already running.
        """
        if self.is_running:
            raise WorkloadError("Workload is already running")
        try:
            import torch
        except ImportError as exc:
            raise WorkloadError(
                "PyTorch is required for the workload generator. "
                "Install it with: pip install 'gpu-thermal-governor[torch]'"
            ) from exc
        if not torch.cuda.is_available():
            raise WorkloadError("No CUDA-capable device detected by PyTorch")
        if self.device_index >= torch.cuda.device_count():
            raise WorkloadError(
                f"CUDA device {self.device_index} not found "
                f"({torch.cuda.device_count()} device(s) available)"
            )
        logger.info("Starting thermal workload on cuda:%d", self.device_index)
        self._error = None
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._workload_loop, args=(torch,), name="gpu-thermal-workload", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Stop the workload thread and wait up to ``timeout`` seconds."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Workload thread did not stop within %.1fs", timeout)
            else:
                self._thread = None

    def __enter__(self) -> PyTorchWorkloadGenerator:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
