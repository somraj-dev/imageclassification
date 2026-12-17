"""Model architectures: Basic CNN and MobileNetV2 Transfer Learning."""

from __future__ import annotations

from typing import Optional

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import DEFAULT_FINE_TUNE_LEARNING_RATE, DEFAULT_IMAGE_SIZE
from src.utils import configure_logging

logger = configure_logging("sip_ml.model_builder")


def build_basic_cnn(
    input_shape: tuple[int, int, int] = (*DEFAULT_IMAGE_SIZE, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.4,
) -> keras.Model:
    """Build a beginner-friendly Convolutional Neural Network with BatchNorm and Dropout."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    inputs = keras.Input(shape=input_shape, name="image_input")
    x = inputs

    for idx, filters in enumerate((32, 64, 128), start=1):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"conv_{idx}")(x)
        x = layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = layers.ReLU(name=f"relu_{idx}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool_{idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="basic_cnn")


def build_mobilenet_v2(
    input_shape: tuple[int, int, int] = (*DEFAULT_IMAGE_SIZE, 3),
    num_classes: int = 2,
    weights: Optional[str] = "imagenet",
    freeze_backbone: bool = True,
    dropout_rate: float = 0.3,
) -> keras.Model:
    """
    Build a MobileNetV2 transfer learning model with a custom classification head.

    Note: Setting weights='imagenet' downloads ~14 MB pretrained weights if not cached.
    Pass weights=None for offline or synthetic smoke tests.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    if weights == "imagenet":
        logger.info("Using MobileNetV2 with ImageNet weights (downloads ~14 MB if not cached).")

    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = not freeze_backbone

    inputs = keras.Input(shape=input_shape, name="image_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="mobilenet_v2_classifier")


def unfreeze_for_fine_tuning(
    model: keras.Model,
    num_layers_to_unfreeze: int = 30,
    learning_rate: float = DEFAULT_FINE_TUNE_LEARNING_RATE,
) -> keras.Model:
    """Unfreeze the top layers of the MobileNetV2 backbone and recompile with a low LR."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            layer.trainable = True
            for sublayer in layer.layers[:-num_layers_to_unfreeze]:
                sublayer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def build_model(
    model_type: str,
    input_shape: tuple[int, int, int] = (*DEFAULT_IMAGE_SIZE, 3),
    num_classes: int = 2,
    weights: Optional[str] = "imagenet",
    freeze_backbone: bool = True,
) -> keras.Model:
    """Factory function to construct the selected model architecture."""
    normalized = model_type.strip().lower()
    if normalized == "cnn":
        return build_basic_cnn(input_shape=input_shape, num_classes=num_classes)
    if normalized == "mobilenet_v2":
        return build_mobilenet_v2(
            input_shape=input_shape,
            num_classes=num_classes,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'cnn' or 'mobilenet_v2'.")
