"""Model evaluation, metrics computation, and visualization report generation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from src.config import (
    BEST_MODEL_FILENAME,
    CLASS_NAMES_FILENAME,
    DEFAULT_BATCH_SIZE,
    GRAPHS_DIR,
    MODELS_DIR,
    PREPROCESSING_CONFIG_FILENAME,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TRAINING_HISTORY_FILENAME,
    ensure_directories,
)
from src.preprocessing import build_tf_datasets
from src.utils import configure_logging, load_json, save_json

logger = configure_logging("sip_ml.evaluate")


def plot_training_curves(
    history: dict[str, list[float]],
    graphs_dir: Path = GRAPHS_DIR,
) -> list[str]:
    """Generate and save training/validation accuracy and loss curves."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    if "accuracy" in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["accuracy"], label="Training Accuracy", marker="o")
        if "val_accuracy" in history:
            ax.plot(history["val_accuracy"], label="Validation Accuracy", marker="s")
        ax.set_title("Model Accuracy over Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)
        acc_path = graphs_dir / "training_accuracy.png"
        fig.savefig(acc_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(acc_path))

    if "loss" in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["loss"], label="Training Loss", marker="o")
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Validation Loss", marker="s")
        ax.set_title("Model Loss over Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        loss_path = graphs_dir / "training_loss.png"
        fig.savefig(loss_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(loss_path))

    return saved_paths


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> str:
    """Plot and save a labeled confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.2), max(5, len(class_names))))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def evaluate_model(
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    graphs_dir: Path = GRAPHS_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Evaluate the saved best model on the held-out test split and save reports/plots."""
    ensure_directories()
    model_path = models_dir / BEST_MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Train a model first.")

    class_names: list[str] = load_json(models_dir / CLASS_NAMES_FILENAME)
    prep_cfg: dict[str, Any] = load_json(models_dir / PREPROCESSING_CONFIG_FILENAME)
    image_size = tuple(prep_cfg.get("image_size", [224, 224]))
    model_type = prep_cfg.get("model_type", "mobilenet_v2")
    already_preprocessed = bool(prep_cfg.get("already_preprocessed", False))

    _, _, test_ds, _ = build_tf_datasets(
        processed_dir=processed_dir,
        image_size=image_size,
        batch_size=batch_size,
        model_type=model_type,
        already_preprocessed=already_preprocessed,
        augment_train=False,
    )
    if test_ds is None:
        raise FileNotFoundError(f"Test dataset split not found in {processed_dir / 'test'}.")

    model = keras.models.load_model(model_path)
    test_loss, _ = model.evaluate(test_ds, verbose=0)

    y_true_batches = []
    for _, labels in test_ds:
        y_true_batches.append(labels.numpy())
    y_true = np.concatenate(y_true_batches, axis=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    roc_auc: Optional[float] = None
    graph_paths: list[str] = []
    if len(class_names) == 2 and y_probs.shape[1] == 2:
        roc_auc = float(roc_auc_score(y_true, y_probs[:, 1]))
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title("Receiver Operating Characteristic (ROC)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        ax.grid(True, alpha=0.3)
        roc_path = graphs_dir / "roc_curve.png"
        fig.savefig(roc_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        graph_paths.append(str(roc_path))

    cm_path = plot_confusion_matrix(cm, class_names, graphs_dir / "confusion_matrix.png")
    graph_paths.append(cm_path)

    history_path = models_dir / TRAINING_HISTORY_FILENAME
    if history_path.exists():
        history = load_json(history_path)
        graph_paths.extend(plot_training_curves(history, graphs_dir))

    summary_text = (
        f"On the held-out test set ({len(y_true)} images across {len(class_names)} classes), "
        f"the model achieved {acc * 100:.2f}% accuracy, weighted precision of {precision:.3f}, "
        f"weighted recall of {recall:.3f}, and weighted F1-score of {f1:.3f}."
    )
    if roc_auc is not None:
        summary_text += f" Binary ROC-AUC is {roc_auc:.3f}."

    report = {
        "test_samples": int(len(y_true)),
        "class_names": class_names,
        "test_loss": float(test_loss),
        "test_accuracy": acc,
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "plain_language_summary": summary_text,
        "graphs": graph_paths,
    }

    save_json(report, reports_dir / "evaluation_report.json")
    (reports_dir / "evaluation_summary.md").write_text(
        f"# Model Evaluation Summary\n\n{summary_text}\n",
        encoding="utf-8",
    )
    logger.info("Evaluation complete: %s", summary_text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SIP image classifier.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    evaluate_model(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
