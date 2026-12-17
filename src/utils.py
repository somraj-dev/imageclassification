"""Utility helpers for seeding, logging, JSON I/O, and compute device detection."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.config import DEFAULT_SEED, LOGS_DIR, SUPPORTED_IMAGE_EXTENSIONS


def configure_logging(
    name: str = "sip_ml",
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return a logger with console and optional file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set reproducible random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def save_json(data: Any, path: Path) -> Path:
    """Serialize data as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path) -> Any:
    """Load JSON data from a file path, raising a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_image_file(path: Path) -> bool:
    """Return True if path is a file with a supported image extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def detect_compute_device() -> dict[str, Any]:
    """Inspect TensorFlow CPU/GPU availability and OS compatibility."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "tensorflow_version": None,
        "gpus": [],
        "cpus": [],
        "device_mode": "CPU",
        "gpu_note": "",
    }

    try:
        import tensorflow as tf

        info["tensorflow_version"] = tf.__version__
        gpus = tf.config.list_physical_devices("GPU")
        cpus = tf.config.list_physical_devices("CPU")
        info["gpus"] = [gpu.name for gpu in gpus]
        info["cpus"] = [cpu.name for cpu in cpus]

        if gpus:
            info["device_mode"] = "GPU"
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception:
                    pass
        else:
            info["device_mode"] = "CPU"
            if platform.system() == "Windows":
                info["gpu_note"] = (
                    "TensorFlow >= 2.11 does not support native Windows GPU. "
                    "Running in CPU mode. For NVIDIA GPU acceleration with TensorFlow, "
                    "run inside WSL2 (Ubuntu) with tensorflow[and-cuda]."
                )
            else:
                info["gpu_note"] = "No compatible GPU detected by TensorFlow; running on CPU."
    except Exception as exc:
        info["gpu_note"] = f"TensorFlow check failed: {exc}"

    return info
