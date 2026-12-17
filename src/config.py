"""Centralized configuration for the SIP Image Classification project."""

from pathlib import Path

# Base paths (all relative to project root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR: Path = DATA_DIR / "preprocessed"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
APP_DIR: Path = PROJECT_ROOT / "app"

# Supported image extensions
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# Default dataset & preprocessing settings
DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_CHANNELS: int = 3
DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)  # train, val, test
DEFAULT_SEED: int = 42

# Default training hyperparameters
DEFAULT_MODEL_TYPE: str = "mobilenet_v2"  # "cnn" or "mobilenet_v2"
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_EPOCHS: int = 15
DEFAULT_LEARNING_RATE: float = 1e-3
DEFAULT_FINE_TUNE_LEARNING_RATE: float = 1e-5
DEFAULT_EARLY_STOPPING_PATIENCE: int = 4
DEFAULT_LR_REDUCE_PATIENCE: int = 2

# Saved artifact filenames
BEST_MODEL_FILENAME: str = "best_model.keras"
CLASS_NAMES_FILENAME: str = "class_names.json"
PREPROCESSING_CONFIG_FILENAME: str = "preprocessing_config.json"
TRAINING_CONFIG_FILENAME: str = "training_config.json"
TRAINING_HISTORY_FILENAME: str = "training_history.json"


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PREPROCESSED_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        GRAPHS_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
        NOTEBOOKS_DIR,
        APP_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
