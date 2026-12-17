"""Configurable training pipeline for CNN and MobileNetV2 image classifiers."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import (
    BEST_MODEL_FILENAME,
    CLASS_NAMES_FILENAME,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EARLY_STOPPING_PATIENCE,
    DEFAULT_EPOCHS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LR_REDUCE_PATIENCE,
    DEFAULT_MODEL_TYPE,
    DEFAULT_SEED,
    LOGS_DIR,
    MODELS_DIR,
    PREPROCESSING_CONFIG_FILENAME,
    PROCESSED_DATA_DIR,
    TRAINING_CONFIG_FILENAME,
    TRAINING_HISTORY_FILENAME,
    ensure_directories,
)
from src.model_builder import build_model, unfreeze_for_fine_tuning
from src.preprocessing import build_tf_datasets
from src.utils import configure_logging, detect_compute_device, load_json, save_json, set_global_seed

logger = configure_logging("sip_ml.train", log_file=LOGS_DIR / "train.log")


@dataclass
class TrainConfig:
    """Hyperparameters and paths for a training run."""

    model_type: str = DEFAULT_MODEL_TYPE
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_EPOCHS
    learning_rate: float = DEFAULT_LEARNING_RATE
    fine_tune_epochs: int = 0
    fine_tune_lr: float = 1e-5
    seed: int = DEFAULT_SEED
    augment_train: bool = True
    weights: Optional[str] = "imagenet"
    processed_dir: Path = PROCESSED_DATA_DIR
    models_dir: Path = MODELS_DIR


def _serialize_history(history_dict: dict[str, list[Any]]) -> dict[str, list[float]]:
    return {k: [float(v) for v in vals] for k, vals in history_dict.items()}


def train_model(
    config: TrainConfig,
    train_ds: Optional[tf.data.Dataset] = None,
    val_ds: Optional[tf.data.Dataset] = None,
    class_names: Optional[list[str]] = None,
    already_preprocessed: Optional[bool] = None,
) -> dict[str, Any]:
    """Execute model training with checkpointing, early stopping, and LR scheduling."""
    ensure_directories()
    set_global_seed(config.seed)
    device_info = detect_compute_device()
    logger.info("Compute device: %s | TF: %s", device_info["device_mode"], device_info["tensorflow_version"])
    if device_info["gpu_note"]:
        logger.info(device_info["gpu_note"])

    if already_preprocessed is None:
        prep_cfg_path = config.models_dir / PREPROCESSING_CONFIG_FILENAME
        if prep_cfg_path.exists():
            prep_cfg = load_json(prep_cfg_path)
            already_preprocessed = bool(prep_cfg.get("already_preprocessed", False))
        else:
            already_preprocessed = False

    if train_ds is None or val_ds is None or class_names is None:
        train_ds, val_ds, _, class_names = build_tf_datasets(
            processed_dir=config.processed_dir,
            image_size=config.image_size,
            batch_size=config.batch_size,
            model_type=config.model_type,
            already_preprocessed=already_preprocessed,
            augment_train=config.augment_train,
            seed=config.seed,
        )

    num_classes = len(class_names)
    input_shape = (*config.image_size, 3)

    model = build_model(
        model_type=config.model_type,
        input_shape=input_shape,
        num_classes=num_classes,
        weights=config.weights if config.model_type == "mobilenet_v2" else None,
        freeze_backbone=True,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    best_model_path = config.models_dir / BEST_MODEL_FILENAME
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=DEFAULT_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=DEFAULT_LR_REDUCE_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(LOGS_DIR / "training_log.csv"), append=False),
    ]

    logger.info(
        "Starting training: model=%s, classes=%d, epochs=%d, batch_size=%d",
        config.model_type,
        num_classes,
        config.epochs,
        config.batch_size,
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    merged_history = _serialize_history(history.history)

    if config.model_type == "mobilenet_v2" and config.fine_tune_epochs > 0:
        logger.info("Starting fine-tuning for %d epochs...", config.fine_tune_epochs)
        model = unfreeze_for_fine_tuning(model, learning_rate=config.fine_tune_lr)
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        for key, vals in _serialize_history(ft_history.history).items():
            merged_history.setdefault(key, []).extend(vals)

    # Ensure artifacts are saved alongside the best model
    save_json(class_names, config.models_dir / CLASS_NAMES_FILENAME)
    save_json(
        {
            "image_size": list(config.image_size),
            "channels": 3,
            "color_mode": "RGB",
            "model_type": config.model_type,
            "already_preprocessed": already_preprocessed,
            "normalization": (
                "none (already preprocessed)"
                if already_preprocessed
                else ("mobilenet_v2 [-1, 1]" if config.model_type == "mobilenet_v2" else "rescale [0, 1]")
            ),
        },
        config.models_dir / PREPROCESSING_CONFIG_FILENAME,
    )

    cfg_dict = asdict(config)
    cfg_dict["processed_dir"] = str(config.processed_dir)
    cfg_dict["models_dir"] = str(config.models_dir)
    cfg_dict["num_classes"] = num_classes
    cfg_dict["device_mode"] = device_info["device_mode"]
    save_json(cfg_dict, config.models_dir / TRAINING_CONFIG_FILENAME)
    save_json(merged_history, config.models_dir / TRAINING_HISTORY_FILENAME)

    return {
        "best_model_path": str(best_model_path),
        "class_names": class_names,
        "history": merged_history,
        "device_info": device_info,
    }


def run_smoke_test(model_type: str = "cnn", models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Run a fast 1-epoch synthetic smoke test without downloading ImageNet weights."""
    set_global_seed(DEFAULT_SEED)
    rng = np.random.default_rng(DEFAULT_SEED)
    num_classes = 3
    img_size = (64, 64)
    x_train = rng.uniform(0, 1, size=(12, *img_size, 3)).astype(np.float32)
    y_train = np.array([0, 1, 2] * 4, dtype=np.int32)
    x_val = rng.uniform(0, 1, size=(6, *img_size, 3)).astype(np.float32)
    y_val = np.array([0, 1, 2] * 2, dtype=np.int32)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(4)

    cfg = TrainConfig(
        model_type=model_type,
        image_size=img_size,
        batch_size=4,
        epochs=1,
        weights=None,
        augment_train=False,
        models_dir=models_dir,
    )
    return train_model(
        cfg,
        train_ds=train_ds,
        val_ds=val_ds,
        class_names=["class_a", "class_b", "class_c"],
        already_preprocessed=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SIP image classification model.")
    parser.add_argument("--model", choices=["cnn", "mobilenet_v2"], default=DEFAULT_MODEL_TYPE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny synthetic 1-epoch test.")
    args = parser.parse_args()

    if args.smoke_test:
        res = run_smoke_test(model_type=args.model)
        logger.info("Smoke test complete. Best model saved to %s", res["best_model_path"])
        return

    cfg = TrainConfig(
        model_type=args.model,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        fine_tune_epochs=args.fine_tune_epochs,
        augment_train=not args.no_augment,
    )
    res = train_model(cfg)
    logger.info("Training finished. Best model saved to %s", res["best_model_path"])


if __name__ == "__main__":
    main()
