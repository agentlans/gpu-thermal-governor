# GPU Adaptive Thermal Governor

A closed-loop **PID thermal governor** for compute workloads on NVIDIA GPUs.

Consumer NVIDIA drivers do not allow software fan control via NVML, meaning traditional fan-curve scripts fail on desktop cards. This package changes the **actuator** instead: when your GPU stays too hot, the governor injects a PID-computed sleep directly into **your** compute loop, giving the card time to shed heat safely.

> **Who is it for?** Developers running long PyTorch (or generic CUDA) jobs on consumer GPUs with limited cooling who prefer *slower-but-safe* over *hot-and-throttled*.
>
> **⚠️ Not a safety system:** This is a software-level governor running inside your process. It does not replace hardware/firmware thermal protections or proper physical cooling.

---

## ✨ Features

* **Sleep-Based PID Control:** Sleep duration scales dynamically based on how far the GPU temperature exceeds your target setpoint.
* **Spike Tolerance:** Built-in Exponential Moving Average (EMA) filter ($\alpha = 0.3$ default) and grace period ignore short thermal blips.
* **Relay Autotuner:** Features an Åström–Hägglund relay test paired with a background PyTorch workload to derive custom Ziegler–Nichols PID gains specifically for your card.
* **Headless/Test Friendly:** Sensors, clocks, and sleep mechanics are fully injectable for testing without a physical GPU.
* **Lightweight & Typed:** Fully typed (`py.typed`) with zero PyTorch import overhead for the core controller.

---

## 📦 Installation

Requires **Python 3.9+** and an NVIDIA driver with NVML support on Linux or Windows.

```bash
# Complete installation with PyTorch support for the autotuner
pip install "gpu-thermal-governor[torch]"

# Core controller only (depends on nvidia-ml-py)
pip install gpu-thermal-governor
```

For editable local development:

```bash
pip install -e ".[dev]"
```

> **Note:** This package relies on `nvidia-ml-py` (providing the `pynvml` module). Avoid installing the unrelated community `pynvml` package in the same environment.

---

## 🚀 Quick Start

### 1. Run the Autotuner (Recommended)

Every GPU features a unique thermal mass and cooling curve. Tailor the PID gains to your hardware:

```bash
gpu-thermal-autotune --setpoint 65
# Equivalent: python -m gpu_thermal_governor.autotuner --setpoint 65
```

> **⚠️ Warning:** This tool intentionally drives the GPU to full load until it reaches your setpoint (up to `--max-duration`, default 300s) and safely aborts if it crosses `--safety-limit` (default 86°C). Choose a realistic target your cooling can handle.

The command outputs optimal gains ready to plug directly into `GPUController(...)`.

### 2. Integrate into Your Training Loop

```python
from gpu_thermal_governor import GPUController

# Use the PID gains provided by the autotuner for your specific card
with GPUController(device_index=0, verbose=True, kp=0.0109, ki=0.0073, kd=0.0041) as gpu:
    for step in range(10_000):
        # ... your training or simulation step ...
        gpu.step(threshold=65.0, grace_period=5.0) # or gpu.step() is enough
```

Check out [`examples/train_loop.py`](examples/train_loop.py) for a complete working example.

---

## ⚙️ How It Works

1. **Sense & Filter:** `step()` reads the GPU core temperature via NVML and smooths readings using an EMA filter.
2. **Grace Period:** When the filtered temperature crosses your `threshold`, an internal timer initiates. No action is taken until the threshold is continuously exceeded for longer than `grace_period` seconds.
3. **PID Actuation:** Once the grace period expires, the PID controller (error = temperature − threshold) calculates a required sleep time (clamped between `0.0` and `1.5` seconds by default), and `step()` **blocks execution for that duration**.
4. **Recovery:** Once the GPU cools below the threshold, timers and PID history automatically reset.

---

## 📋 API Summary

| Component | Description |
| --- | --- |
| `GPUController(...)` | Main governor context manager. Key method: `step(threshold, grace_period) -> float` (returns filtered temperature). Properties: `temperature`, `is_throttling`, `last_sleep`. |
| `PIDController(...)` | Standalone PID helper. Methods: `compute(setpoint, measurement)`, `reset()`. |
| `NVMLSensor` / `TemperatureSensor` | NVML reader and interface protocol for custom mock sensors. |
| `GPUThrottleAutotuner` | Relay autotuner utility. Method: `run_relay_tuning(...) -> PIDGains`. |
| `PyTorchWorkloadGenerator` | Background matrix multiplication load generator with variable `throttle_sleep`. |

---

## ⚠️ Limitations

* NVIDIA GPUs with NVML only; the monitored value is the GPU core temperature.
* `step()` blocks the calling thread by design; it does not throttle other processes.
* Verified only against simulated sensors/plants; behaviour on real hardware depends on your cooling and workload. Always sanity-check the autotuner output.
* The Ziegler–Nichols rules can give aggressive gains; reduce them if the governor oscillates.

---

## 🛠️ Development & Testing

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
python -m build
```

---

## License

MIT — see [LICENSE](LICENSE).
