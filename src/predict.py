"""Inference and prediction module for uploaded or local images."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image
from tensorflow import keras

from src.config import (
    BEST_MODEL_FILENAME,
    CLASS_NAMES_FILENAME,
    MODELS_DIR,
    PREPROCESSING_CONFIG_FILENAME,
)
from src.preprocessing import preprocess_image_array, validate_image_file
from src.utils import load_json


class ImagePredictor:
    """Load a trained Keras model + metadata and run validated image predictions."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        model_path = self.models_dir / BEST_MODEL_FILENAME
        class_path = self.models_dir / CLASS_NAMES_FILENAME
        prep_path = self.models_dir / PREPROCESSING_CONFIG_FILENAME

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Please train a model first."
            )

        self.class_names: list[str] = load_json(class_path)
        self.preprocessing_config: dict[str, Any] = load_json(prep_path)
        self.model: keras.Model = keras.models.load_model(model_path)

        img_size = self.preprocessing_config.get("image_size", [224, 224])
        self.target_size: tuple[int, int] = (int(img_size[0]), int(img_size[1]))
        self.model_type: str = self.preprocessing_config.get("model_type", "mobilenet_v2")
        self.already_preprocessed: bool = bool(
            self.preprocessing_config.get("already_preprocessed", False)
        )

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
    ) -> dict[str, Any]:
        """
        Predict the class of a single image and return raw softmax probabilities.

        Note: Softmax probabilities are model output scores, not calibrated probabilities.
        """
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            ok, err = validate_image_file(img_path)
            if not ok:
                raise ValueError(f"Invalid image file '{img_path}': {err}")

        processed = preprocess_image_array(
            image_input=image_input,
            target_size=self.target_size,
            model_type=self.model_type,
            already_preprocessed=self.already_preprocessed,
        )
        batch = np.expand_dims(processed, axis=0)
        probs = self.model.predict(batch, verbose=0)[0]

        if len(probs) != len(self.class_names):
            raise ValueError(
                f"Model output dimension ({len(probs)}) does not match class_names ({len(self.class_names)})."
            )

        ranked_indices = np.argsort(probs)[::-1]
        top_idx = int(ranked_indices[0])
        top_k_count = 3 if len(self.class_names) >= 3 else len(self.class_names)
        top_predictions = [
            {
                "class_name": self.class_names[int(i)],
                "probability": float(probs[int(i)]),
                "percentage": round(float(probs[int(i)]) * 100.0, 2),
            }
            for i in ranked_indices[:top_k_count]
        ]

        all_probabilities = {
            self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))
        }

        return {
            "predicted_class": self.class_names[top_idx],
            "softmax_score": float(probs[top_idx]),
            "softmax_percentage": round(float(probs[top_idx]) * 100.0, 2),
            "top_predictions": top_predictions,
            "all_probabilities": all_probabilities,
            "calibration_note": (
                "Scores are raw softmax probabilities and have not been post-hoc calibrated."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict class for a single image.")
    parser.add_argument("image_path", type=str, help="Path to the input image.")
    parser.add_argument("--models-dir", type=str, default=str(MODELS_DIR))
    args = parser.parse_args()

    predictor = ImagePredictor(models_dir=Path(args.models_dir))
    result = predictor.predict(Path(args.image_path))
    print(f"Predicted Class: {result['predicted_class']} ({result['softmax_percentage']}%)")
    for item in result["top_predictions"]:
        print(f"  - {item['class_name']}: {item['percentage']}%")


if __name__ == "__main__":
    main()
