"""Streamlit Dashboard for SIP — AI Image Classification and Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BEST_MODEL_FILENAME,
    CLASS_NAMES_FILENAME,
    GRAPHS_DIR,
    MODELS_DIR,
    PREPROCESSING_CONFIG_FILENAME,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TRAINING_CONFIG_FILENAME,
)
from src.predict import ImagePredictor  # noqa: E402
from src.utils import detect_compute_device, is_image_file, load_json  # noqa: E402

st.set_page_config(
    page_title="SIP — AI Image Classification and Prediction System",
    page_icon="🖼️",
    layout="wide",
)


@st.cache_resource
def get_predictor() -> ImagePredictor | None:
    model_path = MODELS_DIR / BEST_MODEL_FILENAME
    if not model_path.exists():
        return None
    return ImagePredictor(models_dir=MODELS_DIR)


def scan_processed_dataset() -> dict:
    """Gather split/class counts and sample image paths from data/processed/."""
    summary: dict[str, dict[str, int]] = {}
    samples: dict[str, list[Path]] = {}
    if not PROCESSED_DATA_DIR.exists():
        return {"counts": summary, "samples": samples}

    for split_dir in sorted(PROCESSED_DATA_DIR.iterdir()):
        if not split_dir.is_dir():
            continue
        split_counts: dict[str, int] = {}
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            imgs = [p for p in sorted(class_dir.iterdir()) if is_image_file(p)]
            split_counts[class_dir.name] = len(imgs)
            if split_dir.name == "train" and class_dir.name not in samples and imgs:
                samples[class_dir.name] = imgs[:3]
        if split_counts:
            summary[split_dir.name] = split_counts
    return {"counts": summary, "samples": samples}


def render_home_page() -> None:
    st.title("SIP — AI Image Classification and Prediction System")
    st.markdown(
        """
        Welcome to the **Student Innovation Project (SIP)** interactive machine learning dashboard.
        This system supports end-to-end image dataset validation, preprocessing, CNN & MobileNetV2
        transfer learning, evaluation reporting, and real-time image prediction.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("System & Compute Status")
        dev = detect_compute_device()
        st.write(f"- **OS / Python:** {dev['os']} {dev['os_release']} | Python {dev['python_version']}")
        st.write(f"- **TensorFlow:** {dev['tensorflow_version'] or 'Not detected'}")
        st.write(f"- **Compute Mode:** {dev['device_mode']}")
        if dev["gpu_note"]:
            st.info(dev["gpu_note"])

    with col2:
        st.subheader("Saved Model Information")
        model_path = MODELS_DIR / BEST_MODEL_FILENAME
        if model_path.exists():
            st.success(f"Loaded model artifact: `{model_path.name}`")
            if (MODELS_DIR / TRAINING_CONFIG_FILENAME).exists():
                t_cfg = load_json(MODELS_DIR / TRAINING_CONFIG_FILENAME)
                st.write(f"- **Architecture:** `{t_cfg.get('model_type', 'unknown')}`")
                st.write(f"- **Image Size:** {t_cfg.get('image_size')}")
                st.write(f"- **Classes:** {t_cfg.get('num_classes')}")
            if (MODELS_DIR / CLASS_NAMES_FILENAME).exists():
                classes = load_json(MODELS_DIR / CLASS_NAMES_FILENAME)
                st.write(f"- **Class Labels:** {', '.join(f'`{c}`' for c in classes)}")
        else:
            st.warning(
                "No trained model found in `models/best_model.keras` yet. "
                "Prepare a dataset and run `python -m src.train` to train a model."
            )


def render_dataset_page() -> None:
    st.header("Dataset Dashboard")
    data = scan_processed_dataset()
    counts = data["counts"]

    if not counts:
        st.info(
            "No processed dataset found in `data/processed/`. "
            "Use `python scripts/prepare_dataset.py` to load and organize your dataset."
        )
        return

    df_counts = pd.DataFrame(counts).fillna(0).astype(int)
    total_images = int(df_counts.values.sum())
    num_classes = len(df_counts.index)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Images", total_images)
    m2.metric("Number of Classes", num_classes)
    m3.metric("Splits Present", ", ".join(df_counts.columns))

    st.subheader("Class Distribution Across Splits")
    st.bar_chart(df_counts)
    st.dataframe(df_counts, use_container_width=True)

    if data["samples"]:
        st.subheader("Sample Training Images")
        for cls_name, img_paths in data["samples"].items():
            st.markdown(f"**Class: `{cls_name}`**")
            cols = st.columns(len(img_paths))
            for col, p in zip(cols, img_paths):
                with col:
                    st.image(Image.open(p), caption=p.name, use_container_width=True)


def render_evaluation_page() -> None:
    st.header("Model Evaluation")
    report_path = REPORTS_DIR / "evaluation_report.json"

    if not report_path.exists():
        st.info(
            "No evaluation report found yet. After training a model, run "
            "`python -m src.evaluate` to generate metrics and plots."
        )
        return

    report = load_json(report_path)
    st.success(report.get("plain_language_summary", ""))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{report['test_accuracy'] * 100:.2f}%")
    c2.metric("Test Loss", f"{report['test_loss']:.4f}")
    c3.metric("Weighted Precision", f"{report['weighted_precision']:.3f}")
    c4.metric("Weighted F1-Score", f"{report['weighted_f1']:.3f}")

    if report.get("roc_auc") is not None:
        st.metric("Binary ROC-AUC", f"{report['roc_auc']:.3f}")

    st.subheader("Training & Evaluation Visualizations")
    graph_files = [
        ("Training & Validation Accuracy", GRAPHS_DIR / "training_accuracy.png"),
        ("Training & Validation Loss", GRAPHS_DIR / "training_loss.png"),
        ("Confusion Matrix", GRAPHS_DIR / "confusion_matrix.png"),
        ("ROC Curve", GRAPHS_DIR / "roc_curve.png"),
    ]
    cols = st.columns(2)
    idx = 0
    for title, g_path in graph_files:
        if g_path.exists():
            with cols[idx % 2]:
                st.image(str(g_path), caption=title, use_container_width=True)
            idx += 1

    st.subheader("Per-Class Classification Metrics")
    cls_df = pd.DataFrame(report.get("classification_report", {})).T
    st.dataframe(cls_df, use_container_width=True)


def render_prediction_page() -> None:
    st.header("Image Prediction")
    predictor = get_predictor()

    if predictor is None:
        st.warning(
            "No trained model is available at `models/best_model.keras`. "
            "Please train a model before running predictions."
        )
        return

    uploaded = st.file_uploader(
        "Upload an image for classification",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception as exc:
            st.error(f"Could not read uploaded image: {exc}")
            return

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption=f"Uploaded: {uploaded.name}", use_container_width=True)

        with col2:
            if st.button("Predict", type="primary", use_container_width=True):
                with st.spinner("Running inference..."):
                    result = predictor.predict(image)

                st.success(f"**Predicted Class:** {result['predicted_class']}")
                st.metric("Top Softmax Score", f"{result['softmax_percentage']:.2f}%")
                st.caption(
                    "Note: Softmax percentages represent raw model output scores and are not "
                    "post-hoc calibrated confidence estimates."
                )

                st.subheader("Top Predictions")
                for item in result["top_predictions"]:
                    st.write(f"- **{item['class_name']}**: {item['percentage']:.2f}%")

                st.subheader("Class Probability Distribution")
                prob_df = pd.DataFrame(
                    {
                        "Class": list(result["all_probabilities"].keys()),
                        "Softmax Score": list(result["all_probabilities"].values()),
                    }
                ).set_index("Class")
                st.bar_chart(prob_df)


def render_about_page() -> None:
    st.header("About This Project")
    st.markdown(
        """
        ### Project Objective
        Build a reproducible, modular, and beginner-friendly image classification system for
        academic demonstration and future expansion under the Student Innovation Project (SIP).

        ### Technology Stack
        - **Deep Learning:** TensorFlow & Keras (Custom CNN + MobileNetV2 Transfer Learning)
        - **Data & Metrics:** NumPy, Pandas, Scikit-learn, Pillow, OpenCV
        - **Visualization:** Matplotlib, Seaborn
        - **Web Interface:** Streamlit
        - **Dataset Integration:** Kaggle API & Local Preprocessed Datasets

        ### Machine Learning Methodology
        1. **Validation & Integrity:** Detect corrupted images, inspect class balance, and hash-check duplicates.
        2. **Leakage-Safe Splitting:** Preserve official splits or perform group-aware stratified splitting (70% train / 15% val / 15% test).
        3. **Preprocessing & Augmentation:** Resize to 224×224 RGB, apply model-specific scaling without double-preprocessing already preprocessed datasets, and augment training data.
        4. **Training & Checkpointing:** Train with Adam, EarlyStopping, ReduceLROnPlateau, and save the best validation checkpoint in `.keras` format.
        5. **Evaluation & Inference:** Report accuracy, precision, recall, F1-score, confusion matrix, and serve predictions through Streamlit.
        """
    )


PAGES = {
    "Home": render_home_page,
    "Dataset Dashboard": render_dataset_page,
    "Model Evaluation": render_evaluation_page,
    "Prediction": render_prediction_page,
    "About": render_about_page,
}

with st.sidebar:
    st.title("Navigation")
    selected_page = st.radio("Go to", list(PAGES.keys()))

PAGES[selected_page]()
