"""Data validation, duplicate detection, splitting, and preprocessing pipeline."""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
import tensorflow as tf

from src.config import (
    CLASS_NAMES_FILENAME,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    DEFAULT_SPLIT_RATIOS,
    MODELS_DIR,
    PREPROCESSING_CONFIG_FILENAME,
    PROCESSED_DATA_DIR,
)
from src.utils import configure_logging, save_json

logger = configure_logging("sip_ml.preprocessing")


def validate_image_file(image_path: Path) -> tuple[bool, Optional[str]]:
    """Verify that an image file exists, is non-empty, and can be decoded as RGB."""
    if not image_path.exists() or not image_path.is_file():
        return False, "File does not exist"
    if image_path.stat().st_size == 0:
        return False, "Empty file (0 bytes)"

    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.convert("RGB")
        return True, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc)


def compute_file_hash(image_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for exact duplicate detection."""
    hasher = hashlib.sha256()
    with image_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_dataset_integrity(
    records: list[dict[str, str]],
    check_duplicates: bool = True,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> dict[str, Any]:
    """
    Validate all dataset images, count class distributions, detect duplicates,
    and check whether images already appear uniformly resized/preprocessed.
    """
    valid_records: list[dict[str, str]] = []
    corrupted_files: list[dict[str, str]] = []
    class_counts: Counter[str] = Counter()
    dimensions: Counter[tuple[int, int]] = Counter()
    hash_to_paths: dict[str, list[str]] = defaultdict(list)

    for rec in records:
        path = Path(rec["path"])
        ok, err = validate_image_file(path)
        if not ok:
            corrupted_files.append({"path": str(path), "error": err or "Unknown error"})
            continue

        with Image.open(path) as img:
            dimensions[img.size] += 1

        rec_copy = dict(rec)
        if check_duplicates:
            file_hash = compute_file_hash(path)
            hash_to_paths[file_hash].append(str(path))
            # Group identical files together so they never leak across splits
            rec_copy["source_group"] = file_hash
        valid_records.append(rec_copy)
        class_counts[rec["label"]] += 1

    duplicate_groups = [paths for paths in hash_to_paths.values() if len(paths) > 1]
    all_match_target = len(dimensions) == 1 and target_size in dimensions

    return {
        "total_scanned": len(records),
        "valid_count": len(valid_records),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "class_distribution": dict(sorted(class_counts.items())),
        "unique_dimensions": {f"{w}x{h}": c for (w, h), c in dimensions.items()},
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_groups": duplicate_groups[:20],  # cap preview for readability
        "all_match_target_size": all_match_target,
        "valid_records": valid_records,
    }


def preprocess_image_array(
    image_input: Union[Path, str, Image.Image, np.ndarray],
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    model_type: str = "mobilenet_v2",
    already_preprocessed: bool = False,
) -> np.ndarray:
    """
    Load/convert an image to RGB, resize if needed, and apply model-specific normalization.

    When already_preprocessed=True, skips normalization/rescaling to prevent
    double-preprocessing.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            pil_img = img.convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8 and not already_preprocessed:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr.astype(np.uint8)) if arr.dtype == np.uint8 else None
        if pil_img is None:
            # Already float array
            tensor = tf.image.resize(arr, target_size).numpy().astype(np.float32)
            if already_preprocessed:
                return tensor
            if model_type == "mobilenet_v2":
                return tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
            return tensor / 255.0
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    if pil_img.size != target_size:
        pil_img = pil_img.resize(target_size, Image.Resampling.BILINEAR)

    arr = np.asarray(pil_img, dtype=np.float32)
    if already_preprocessed:
        return arr

    if model_type == "mobilenet_v2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return arr / 255.0


def split_dataset_stratified(
    records: list[dict[str, str]],
    ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
    seed: int = DEFAULT_SEED,
    preserve_existing_splits: bool = True,
) -> dict[str, list[dict[str, str]]]:
    """
    Split records into train, val, and test sets.

    Preserves official splits if present; otherwise performs group-aware /
    stratified splitting to prevent duplicate/source leakage across splits.
    """
    if preserve_existing_splits and any(r.get("split") for r in records):
        splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
        unassigned: list[dict[str, str]] = []
        for rec in records:
            sp = rec.get("split", "")
            if sp in splits:
                splits[sp].append(rec)
            else:
                unassigned.append(rec)

        # If dataset only provided train/test, carve validation from train
        if splits["train"] and not splits["val"] and not unassigned:
            val_ratio = ratios[1] / (ratios[0] + ratios[1])
            sub_splits = _split_train_val_only(splits["train"], val_ratio=val_ratio, seed=seed)
            splits["train"] = sub_splits["train"]
            splits["val"] = sub_splits["val"]
        return splits

    train_r, val_r, test_r = ratios
    if not np.isclose(train_r + val_r + test_r, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    labels = np.array([r["label"] for r in records])
    groups = np.array([r.get("source_group") or r["path"] for r in records])
    indices = np.arange(len(records))

    has_duplicate_groups = len(set(groups)) < len(groups)
    if has_duplicate_groups:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_r + test_r), random_state=seed)
        train_idx, temp_idx = next(gss1.split(indices, labels, groups))
        temp_labels = labels[temp_idx]
        temp_groups = groups[temp_idx]
        rel_test = test_r / (val_r + test_r)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(gss2.split(temp_idx, temp_labels, temp_groups))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    else:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_r + test_r), random_state=seed)
        train_idx, temp_idx = next(sss1.split(indices, labels))
        temp_labels = labels[temp_idx]
        rel_test = test_r / (val_r + test_r)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(sss2.split(temp_idx, temp_labels))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]

    return {
        "train": [records[i] for i in train_idx],
        "val": [records[i] for i in val_idx],
        "test": [records[i] for i in test_idx],
    }


def _split_train_val_only(
    train_records: list[dict[str, str]],
    val_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    labels = np.array([r["label"] for r in train_records])
    indices = np.arange(len(train_records))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(sss.split(indices, labels))
    return {
        "train": [train_records[i] for i in tr_idx],
        "val": [train_records[i] for i in va_idx],
    }


def prepare_processed_datasets(
    splits: dict[str, list[dict[str, str]]],
    class_names: list[str],
    output_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    model_type: str = "mobilenet_v2",
    already_preprocessed: bool = False,
    clean_output: bool = True,
) -> dict[str, Any]:
    """
    Copy validated split images into data/processed/{train,val,test}/{class}/
    without modifying original raw/preprocessed files, and save class & preprocessing metadata.
    """
    if clean_output and output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)

    counts: dict[str, dict[str, int]] = {}
    for split_name, items in splits.items():
        counts[split_name] = {}
        for item in items:
            label = item["label"]
            src_path = Path(item["path"])
            dest_class_dir = output_dir / split_name / label
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_class_dir / src_path.name
            if dest_path.exists():
                dest_path = dest_class_dir / f"{src_path.stem}_{abs(hash(str(src_path))) % 10000}{src_path.suffix}"
            shutil.copy2(src_path, dest_path)
            counts[split_name][label] = counts[split_name].get(label, 0) + 1

    preprocessing_config = {
        "image_size": list(target_size),
        "channels": 3,
        "color_mode": "RGB",
        "model_type": model_type,
        "already_preprocessed": already_preprocessed,
        "normalization": (
            "none (already preprocessed)"
            if already_preprocessed
            else ("mobilenet_v2 [-1, 1]" if model_type == "mobilenet_v2" else "rescale [0, 1]")
        ),
    }

    save_json(class_names, models_dir / CLASS_NAMES_FILENAME)
    save_json(preprocessing_config, models_dir / PREPROCESSING_CONFIG_FILENAME)

    return {
        "processed_dir": str(output_dir),
        "class_names": class_names,
        "split_counts": counts,
        "preprocessing_config": preprocessing_config,
    }


def build_tf_datasets(
    processed_dir: Path = PROCESSED_DATA_DIR,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    model_type: str = "mobilenet_v2",
    already_preprocessed: bool = False,
    augment_train: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset, Optional[tf.data.Dataset], list[str]]:
    """Build train, validation, and optional test tf.data.Dataset pipelines."""
    train_dir = processed_dir / "train"
    val_dir = processed_dir / "val"
    test_dir = processed_dir / "test"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Processed train/val directories not found in {processed_dir}. "
            "Run scripts/prepare_dataset.py first."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=seed,
    )
    class_names = list(train_ds.class_names)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
        class_names=class_names,
    )

    test_ds = None
    if test_dir.exists() and any(test_dir.iterdir()):
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="int",
            shuffle=False,
            class_names=class_names,
        )

    augmentation_layer = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.08, seed=seed),
            tf.keras.layers.RandomZoom(0.1, seed=seed),
        ],
        name="data_augmentation",
    )

    def _preprocess(images: tf.Tensor, labels: tf.Tensor, is_train: bool) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32)
        if is_train and augment_train and not already_preprocessed:
            images = augmentation_layer(images, training=True)
        if not already_preprocessed:
            if model_type == "mobilenet_v2":
                images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
            else:
                images = images / 255.0
        return images, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: _preprocess(x, y, True), num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(lambda x, y: _preprocess(x, y, False), num_parallel_calls=autotune).prefetch(autotune)
    if test_ds is not None:
        test_ds = test_ds.map(lambda x, y: _preprocess(x, y, False), num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names
