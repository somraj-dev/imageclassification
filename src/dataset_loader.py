"""Dataset loading utilities for Kaggle datasets and local/preprocessed datasets."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from src.config import PREPROCESSED_DATA_DIR, RAW_DATA_DIR
from src.utils import configure_logging, is_image_file

logger = configure_logging("sip_ml.dataset_loader")

SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


class AmbiguousDatasetError(ValueError):
    """Raised when a dataset's folder or label structure cannot be inferred safely."""


@dataclass
class DatasetDiscoveryResult:
    """Structured summary of a discovered image dataset."""

    root_dir: Path
    structure_type: str  # "presplit_folders", "class_folders", or "csv_labels"
    class_names: list[str]
    records: list[dict[str, str]]  # keys: path, label, split (optional), source_group
    has_official_splits: bool
    suspected_preprocessed: bool


def authenticate_kaggle() -> None:
    """Authenticate Kaggle API using .env / environment variables or ~/.kaggle/kaggle.json."""
    load_dotenv()

    env_user = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if (not env_user or not env_key) and not kaggle_json.exists():
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY in a local "
            ".env file (never commit it) or place kaggle.json at ~/.kaggle/kaggle.json."
        )


def download_kaggle_dataset(
    dataset_slug: str,
    dest_dir: Path = RAW_DATA_DIR,
    unzip: bool = True,
) -> Path:
    """Download a dataset from Kaggle by 'owner/dataset-name' slug into dest_dir."""
    if "/" not in dataset_slug:
        raise ValueError(
            f"Invalid Kaggle dataset identifier '{dataset_slug}'. Expected 'owner/dataset-name'."
        )

    authenticate_kaggle()
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ImportError("kaggle package is not installed. Run: pip install kaggle") from exc

    api = KaggleApi()
    api.authenticate()

    logger.info("Downloading Kaggle dataset '%s' into %s ...", dataset_slug, dest_dir)
    api.dataset_download_files(dataset_slug, path=str(dest_dir), unzip=unzip)
    logger.info("Download complete.")
    return dest_dir


def extract_zip_dataset(zip_path: Path, dest_dir: Path = RAW_DATA_DIR) -> Path:
    """Extract a locally downloaded Kaggle ZIP archive into dest_dir."""
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s to %s ...", zip_path, dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    logger.info("Extraction complete.")
    return dest_dir


def _collect_class_folder_records(
    base_dir: Path,
    split_name: Optional[str] = None,
) -> list[dict[str, str]]:
    """Collect image records from immediate class subfolders under base_dir."""
    records: list[dict[str, str]] = []
    class_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])

    for class_dir in class_dirs:
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if is_image_file(file_path):
                records.append(
                    {
                        "path": str(file_path),
                        "label": class_name,
                        "split": split_name or "",
                        "source_group": file_path.stem,
                    }
                )
    return records


def _discover_from_csv(
    root_dir: Path,
    csv_path: Path,
    image_col: str,
    label_col: str,
    split_col: Optional[str] = None,
) -> DatasetDiscoveryResult:
    """Discover dataset records from a CSV label mapping file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Label CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in (image_col, label_col) if c not in df.columns]
    if missing_cols:
        raise AmbiguousDatasetError(
            f"CSV '{csv_path.name}' is missing required column(s): {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    records: list[dict[str, str]] = []
    for _, row in df.iterrows():
        rel_img = str(row[image_col]).strip()
        label = str(row[label_col]).strip()
        candidate = root_dir / rel_img
        if not candidate.exists():
            matches = list(root_dir.rglob(Path(rel_img).name))
            if len(matches) == 1:
                candidate = matches[0]
            else:
                continue

        if not is_image_file(candidate):
            continue

        split_val = ""
        if split_col and split_col in df.columns:
            raw_split = str(row[split_col]).strip().lower()
            split_val = SPLIT_ALIASES.get(raw_split, "")

        records.append(
            {
                "path": str(candidate),
                "label": label,
                "split": split_val,
                "source_group": candidate.stem,
            }
        )

    if not records:
        raise AmbiguousDatasetError(
            f"No valid image files matched between CSV '{csv_path}' and directory '{root_dir}'."
        )

    class_names = sorted({r["label"] for r in records})
    has_splits = any(bool(r["split"]) for r in records)
    suspected_preprocessed = PREPROCESSED_DATA_DIR in root_dir.parents or root_dir == PREPROCESSED_DATA_DIR

    return DatasetDiscoveryResult(
        root_dir=root_dir,
        structure_type="csv_labels",
        class_names=class_names,
        records=records,
        has_official_splits=has_splits,
        suspected_preprocessed=suspected_preprocessed,
    )


def discover_dataset_structure(
    root_dir: Path,
    csv_path: Optional[Path] = None,
    image_col: str = "filename",
    label_col: str = "label",
    split_col: Optional[str] = None,
) -> DatasetDiscoveryResult:
    """
    Auto-detect dataset layout (presplit folders, class folders, or CSV labels).

    Raises AmbiguousDatasetError if the layout is unclear so the user can clarify
    before any processing occurs.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root_dir}")

    if csv_path is not None:
        return _discover_from_csv(root_dir, csv_path, image_col, label_col, split_col)

    # Unwrap single nested wrapper folder if it contains no direct images
    effective_root = root_dir
    for _ in range(2):
        subdirs = [d for d in effective_root.iterdir() if d.is_dir()]
        direct_images = [f for f in effective_root.iterdir() if is_image_file(f)]
        if len(subdirs) == 1 and not direct_images:
            effective_root = subdirs[0]
        else:
            break

    subdirs = sorted([d for d in effective_root.iterdir() if d.is_dir()])
    direct_images = [f for f in effective_root.iterdir() if is_image_file(f)]
    suspected_preprocessed = (
        PREPROCESSED_DATA_DIR in root_dir.parents or root_dir == PREPROCESSED_DATA_DIR
    )

    if not subdirs and direct_images:
        raise AmbiguousDatasetError(
            f"Found {len(direct_images)} images directly inside '{effective_root}' without "
            "class subfolders or a CSV label file. Please organize into class subfolders or "
            "provide a CSV mapping file."
        )

    if not subdirs:
        raise AmbiguousDatasetError(
            f"No class folders or images found in '{root_dir}'. Please add a dataset first."
        )

    subdir_names_lower = {d.name.lower(): d for d in subdirs}
    matched_splits = {
        SPLIT_ALIASES[name]: path
        for name, path in subdir_names_lower.items()
        if name in SPLIT_ALIASES
    }

    if matched_splits:
        records: list[dict[str, str]] = []
        for split_name, split_dir in matched_splits.items():
            records.extend(_collect_class_folder_records(split_dir, split_name=split_name))
        if not records:
            raise AmbiguousDatasetError(
                f"Detected split folders {list(matched_splits.keys())} in '{effective_root}', "
                "but no class subfolders with valid images were found inside them."
            )
        class_names = sorted({r["label"] for r in records})
        return DatasetDiscoveryResult(
            root_dir=effective_root,
            structure_type="presplit_folders",
            class_names=class_names,
            records=records,
            has_official_splits=True,
            suspected_preprocessed=suspected_preprocessed,
        )

    # Otherwise treat immediate subdirectories as class folders
    records = _collect_class_folder_records(effective_root)
    if not records:
        raise AmbiguousDatasetError(
            f"Found subdirectories {[d.name for d in subdirs]} in '{effective_root}', "
            "but no supported image files (.jpg, .jpeg, .png, .bmp) were found."
        )

    class_names = sorted({r["label"] for r in records})
    if len(class_names) < 2:
        raise AmbiguousDatasetError(
            f"Only {len(class_names)} class detected ({class_names}) in '{effective_root}'. "
            "At least 2 classes are required for classification."
        )

    return DatasetDiscoveryResult(
        root_dir=effective_root,
        structure_type="class_folders",
        class_names=class_names,
        records=records,
        has_official_splits=False,
        suspected_preprocessed=suspected_preprocessed,
    )
