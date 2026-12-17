"""Unit tests for dataset loading, integrity validation, splitting, and preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import AmbiguousDatasetError, discover_dataset_structure  # noqa: E402
from src.preprocessing import (  # noqa: E402
    inspect_dataset_integrity,
    preprocess_image_array,
    split_dataset_stratified,
    validate_image_file,
)


def _create_dummy_image(path: Path, size: tuple[int, int] = (128, 128), color=(120, 40, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")


def test_dataset_discovery_and_corrupted_detection(tmp_path: Path) -> None:
    # Create 2 classes with valid images + 1 corrupted file
    for i in range(5):
        _create_dummy_image(tmp_path / "cats" / f"cat_{i}.png", color=(10 + i, 20, 30))
        _create_dummy_image(tmp_path / "dogs" / f"dog_{i}.png", color=(200 + i, 50, 60))

    corrupted_path = tmp_path / "cats" / "bad.jpg"
    corrupted_path.write_bytes(b"not-an-image")

    discovery = discover_dataset_structure(tmp_path)
    assert discovery.structure_type == "class_folders"
    assert discovery.class_names == ["cats", "dogs"]
    assert len(discovery.records) == 11

    inspection = inspect_dataset_integrity(discovery.records, target_size=(224, 224))
    assert inspection["valid_count"] == 10
    assert inspection["corrupted_count"] == 1
    assert inspection["class_distribution"] == {"cats": 5, "dogs": 5}


def test_ambiguous_flat_directory_raises(tmp_path: Path) -> None:
    _create_dummy_image(tmp_path / "img1.png")
    with pytest.raises(AmbiguousDatasetError):
        discover_dataset_structure(tmp_path)


def test_stratified_split_ratios_and_no_leakage(tmp_path: Path) -> None:
    records = []
    for cls in ("class_a", "class_b"):
        for i in range(10):
            p = tmp_path / cls / f"{cls}_{i}.png"
            _create_dummy_image(p, color=(i * 10, 50, 50))
            records.append({"path": str(p), "label": cls, "split": "", "source_group": f"{cls}_{i}"})

    splits = split_dataset_stratified(records, ratios=(0.70, 0.15, 0.15), seed=42)
    assert len(splits["train"]) == 14
    assert len(splits["val"]) == 3
    assert len(splits["test"]) == 3

    train_paths = {r["path"] for r in splits["train"]}
    val_paths = {r["path"] for r in splits["val"]}
    test_paths = {r["path"] for r in splits["test"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_preprocess_image_dimensions_and_double_preprocess_guard(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    _create_dummy_image(img_path, size=(100, 80), color=(255, 0, 0))

    arr_cnn = preprocess_image_array(img_path, target_size=(224, 224), model_type="cnn", already_preprocessed=False)
    assert arr_cnn.shape == (224, 224, 3)
    assert 0.0 <= float(arr_cnn.min()) <= float(arr_cnn.max()) <= 1.0

    arr_mobilenet = preprocess_image_array(
        img_path, target_size=(224, 224), model_type="mobilenet_v2", already_preprocessed=False
    )
    assert arr_mobilenet.shape == (224, 224, 3)
    assert -1.0 <= float(arr_mobilenet.min()) <= float(arr_mobilenet.max()) <= 1.0

    arr_pre = preprocess_image_array(
        img_path, target_size=(224, 224), model_type="cnn", already_preprocessed=True
    )
    assert arr_pre.shape == (224, 224, 3)
    assert float(arr_pre.max()) == pytest.approx(255.0)


def test_validate_image_file_handles_missing(tmp_path: Path) -> None:
    ok, err = validate_image_file(tmp_path / "missing.jpg")
    assert ok is False
    assert err is not None
