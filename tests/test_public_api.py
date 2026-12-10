import subprocess
import sys

import gpu_thermal_governor as pkg


def test_public_names_resolve():
    for name in pkg.__all__:
        assert getattr(pkg, name) is not None, name
    assert isinstance(pkg.__version__, str) and pkg.__version__


def test_unknown_attribute():
    assert not hasattr(pkg, "does_not_exist")


def test_import_has_no_heavy_side_effects():
    code = (
        "import sys, gpu_thermal_governor;"
        "bad=[m for m in ('torch','pynvml','gpu_thermal_governor.autotuner') if m in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_module_entry_points_run():
    for target in (["-m", "gpu_thermal_governor"], ["-m", "gpu_thermal_governor.autotuner"]):
        out = subprocess.run([sys.executable, *target, "--version"], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert pkg.__version__ in out.stdout
        assert "RuntimeWarning" not in out.stderr
