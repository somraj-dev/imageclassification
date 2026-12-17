"""CLI script to download, validate, inspect, and split an image dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MODEL_TYPE,
    DEFAULT_SEED,
    PREPROCESSED_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
)
from src.dataset_loader import (  # noqa: E402
    AmbiguousDatasetError,
    discover_dataset_structure,
    download_kaggle_dataset,
    extract_zip_dataset,
)
from src.preprocessing import (  # noqa: E402
    inspect_dataset_integrity,
    prepare_processed_datasets,
    split_dataset_stratified,
)
from src.utils import save_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate SIP image dataset.")
    parser.add_argument("--source", choices=["raw", "preprocessed"], default="raw")
    parser.add_argument("--kaggle-dataset", type=str, default=None, help="Kaggle slug owner/dataset.")
    parser.add_argument("--zip-path", type=str, default=None, help="Local Kaggle ZIP file path.")
    parser.add_argument("--csv-path", type=str, default=None, help="Optional CSV label mapping.")
    parser.add_argument("--image-col", type=str, default="filename")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--split-col", type=str, default=None)
    parser.add_argument("--model-type", choices=["cnn", "mobilenet_v2"], default=DEFAULT_MODEL_TYPE)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument(
        "--already-preprocessed",
        action="store_true",
        help="Skip normalization/augmentation if images are already preprocessed.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    ensure_directories()
    target_dir = PREPROCESSED_DATA_DIR if args.source == "preprocessed" else RAW_DATA_DIR

    if args.kaggle_dataset:
        download_kaggle_dataset(args.kaggle_dataset, dest_dir=RAW_DATA_DIR, unzip=True)
        target_dir = RAW_DATA_DIR
    elif args.zip_path:
        extract_zip_dataset(Path(args.zip_path), dest_dir=target_dir)

    try:
        discovery = discover_dataset_structure(
            root_dir=target_dir,
            csv_path=Path(args.csv_path) if args.csv_path else None,
            image_col=args.image_col,
            label_col=args.label_col,
            split_col=args.split_col,
        )
    except (FileNotFoundError, AmbiguousDatasetError) as exc:
        print(f"[CLARIFICATION NEEDED] {exc}")
        return 1

    target_size = (args.image_size, args.image_size)
    inspection = inspect_dataset_integrity(
        discovery.records,
        check_duplicates=True,
        target_size=target_size,
    )
    save_json(
        {k: v for k, v in inspection.items() if k != "valid_records"},
        REPORTS_DIR / "dataset_inspection.json",
    )

    print(f"Detected structure: {discovery.structure_type}")
    print(f"Classes ({len(discovery.class_names)}): {discovery.class_names}")
    print(f"Valid images: {inspection['valid_count']} / {inspection['total_scanned']}")
    print(f"Corrupted images: {inspection['corrupted_count']}")
    print(f"Duplicate groups: {inspection['duplicate_group_count']}")
    print(f"Class distribution: {inspection['class_distribution']}")

    already_preprocessed = args.already_preprocessed or discovery.suspected_preprocessed
    if inspection["all_match_target_size"] and not already_preprocessed:
        print(
            "[NOTE] All images already match target dimensions. If they are already normalized "
            "or augmented, re-run with --already-preprocessed to avoid double preprocessing."
        )

    splits = split_dataset_stratified(
        inspection["valid_records"],
        seed=args.seed,
        preserve_existing_splits=discovery.has_official_splits,
    )
    summary = prepare_processed_datasets(
        splits=splits,
        class_names=discovery.class_names,
        output_dir=PROCESSED_DATA_DIR,
        target_size=target_size,
        model_type=args.model_type,
        already_preprocessed=already_preprocessed,
    )
    print("Dataset prepared in data/processed/:", summary["split_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
