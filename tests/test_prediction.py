"""Unit tests for model construction, saving/loading, and prediction pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_builder import build_model  # noqa: E402
from src.predict import ImagePredictor  # noqa: E402
from src.train import run_smoke_test  # noqa: E402


def test_model_output_dimensions() -> None:
    cnn = build_model("cnn", input_shape=(64, 64, 3), num_classes=4)
    assert cnn.output_shape == (None, 4)

    mobilenet = build_model("mobilenet_v2", input_shape=(96, 96, 3), num_classes=3, weights=None)
    assert mobilenet.output_shape == (None, 3)


def test_smoke_train_save_reload_and_predict(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    res = run_smoke_test(model_type="cnn", models_dir=models_dir)
    assert Path(res["best_model_path"]).exists()

    predictor = ImagePredictor(models_dir=models_dir)
    sample_img_path = tmp_path / "test_img.png"
    Image.new("RGB", (64, 64), color=(100, 150, 200)).save(sample_img_path)

    pred = predictor.predict(sample_img_path)
    assert pred["predicted_class"] in ["class_a", "class_b", "class_c"]
    assert len(pred["top_predictions"]) == 3
    assert np.isclose(sum(pred["all_probabilities"].values()), 1.0, atol=1e-4)


def test_predictor_rejects_missing_model_and_bad_image(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ImagePredictor(models_dir=tmp_path / "empty_models")

    models_dir = tmp_path / "models"
    run_smoke_test(model_type="cnn", models_dir=models_dir)
    predictor = ImagePredictor(models_dir=models_dir)

    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        predictor.predict(bad_file)
