"""Keep a PyTorch compute loop under 65 °C with GPUController.

Requires an NVIDIA GPU, ``pip install "gpu-thermal-governor[torch]"``.
Run the autotuner first and substitute your own gains below.
"""

import torch

from gpu_thermal_governor import GPUController


def main() -> None:
    device = torch.device("cuda:0")
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)

    with GPUController(device_index=0, verbose=True, kp=0.0109, ki=0.0073, kd=0.0041) as gpu:
        for _ in range(2000):
            torch.matmul(a, b)  # stand-in for a training step
            torch.cuda.synchronize()
            gpu.step(threshold=65.0, grace_period=5.0)


if __name__ == "__main__":
    main()
