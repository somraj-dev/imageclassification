"""Environment and dependency validation script for the SIP ML project."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import detect_compute_device  # noqa: E402

REQUIRED_PACKAGES = [
    ("tensorflow", "TensorFlow"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("sklearn", "Scikit-learn"),
    ("cv2", "OpenCV"),
    ("PIL", "Pillow"),
    ("streamlit", "Streamlit"),
    ("kaggle", "Kaggle API"),
    ("tqdm", "tqdm"),
    ("dotenv", "python-dotenv"),
    ("jupyter", "Jupyter"),
    ("ipykernel", "ipykernel"),
]


def main() -> int:
    print("=== SIP Image Classification Environment Check ===")
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python: {platform.python_version()} ({sys.executable})")

    missing = []
    print("\n--- Dependency Versions ---")
    for module_name, display_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            print(f"[OK] {display_name:<15} {version}")
        except ImportError as exc:
            print(f"[MISSING] {display_name:<15} ({exc})")
            missing.append(display_name)

    print("\n--- Compute Device Check ---")
    device_info = detect_compute_device()
    print(f"Mode: {device_info['device_mode']}")
    print(f"CPUs: {device_info['cpus']}")
    print(f"GPUs: {device_info['gpus']}")
    if device_info["gpu_note"]:
        print(f"Note: {device_info['gpu_note']}")

    if missing:
        print(f"\nERROR: Missing packages: {', '.join(missing)}")
        return 1

    print("\nAll required dependencies are installed and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
