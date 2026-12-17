# SIP — AI Image Classification and Prediction System

## 1. Project Overview
A complete, beginner-friendly, end-to-end machine learning project built for the **Student Innovation Project (SIP)**. It supports importing image datasets from Kaggle or local preprocessed folders, validating and splitting data safely, training either a custom Convolutional Neural Network (CNN) or a MobileNetV2 transfer learning model, evaluating performance with clear visualizations, and serving predictions through an interactive Streamlit dashboard.

## 2. Problem Statement Template
> *[Customize for your SIP domain]*  
> Manual visual inspection and classification of **[insert domain objects, e.g., plant leaves / medical scans / waste materials]** is time-consuming, subjective, and error-prone. This project builds an automated deep learning image classification system capable of identifying **[number]** categories with high consistency and presenting predictions through an accessible web interface.

## 3. Objectives
- Support both Kaggle datasets (`data/raw/`) and already-preprocessed datasets (`data/preprocessed/`).
- Validate image integrity, detect corrupted files and duplicates, and prevent train/validation/test data leakage.
- Provide two selectable architectures: a custom **Basic CNN** and **MobileNetV2** transfer learning.
- Generate academic-ready evaluation reports, confusion matrices, and training curves.
- Deliver an interactive **Streamlit** web application for live image prediction.

## 4. Technology Stack
- **Language:** Python 3.12
- **Deep Learning:** TensorFlow & Keras
- **Data & Metrics:** NumPy, Pandas, Scikit-learn, Pillow, OpenCV
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit
- **Dataset Integration:** Kaggle API, `python-dotenv`, `tqdm`
- **Notebooks & Testing:** Jupyter, `ipykernel`, `pytest`

## 5. System Requirements
- **OS:** Windows 10/11 (64-bit), macOS, or Linux
- **Python:** 3.11 or 3.12 (recommended for TensorFlow compatibility)
- **RAM:** 8 GB minimum (16+ GB recommended)
- **GPU Note (Windows):** TensorFlow `>=2.11` runs on **CPU** natively on Windows. To use an NVIDIA GPU (such as an RTX 5050) with TensorFlow, run the project inside **WSL2 (Ubuntu)** with `tensorflow[and-cuda]`.

## 6. Installation Steps

Navigate into the project folder:
```powershell
cd sip-image-classification
```

Create and activate the virtual environment:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:
```powershell
pip install -r requirements.txt
```

Validate the environment:
```powershell
python scripts/check_environment.py
```

## 7. Dataset Setup

### Option A: Kaggle Dataset
1. Copy `.env.example` to `.env` and add your `KAGGLE_USERNAME` and `KAGGLE_KEY` (or place `kaggle.json` in `C:\Users\<YourUser>\.kaggle\kaggle.json`). **Never commit `.env` or `kaggle.json`.**
2. Run:
```powershell
python scripts/prepare_dataset.py --source raw --kaggle-dataset owner/dataset-name --model-type mobilenet_v2
```
Or extract a downloaded Kaggle ZIP:
```powershell
python scripts/prepare_dataset.py --source raw --zip-path path\to\dataset.zip --model-type mobilenet_v2
```

### Option B: Already Preprocessed Dataset
Place class-wise folders (or official `train/`, `val/`, `test/` folders) inside `data/preprocessed/` and run:
```powershell
python scripts/prepare_dataset.py --source preprocessed --already-preprocessed --model-type mobilenet_v2
```

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.bmp`.  
If your dataset uses a CSV label file, pass `--csv-path path\to\labels.csv --image-col filename --label-col label`.

## 8. Preprocessing Workflow
1. **Integrity Check:** Verifies every image can be decoded as RGB and logs corrupted files.
2. **Duplicate Detection:** Computes SHA-256 hashes so identical images are grouped together and never split across train/val/test.
3. **Splitting:** Preserves official splits if present; otherwise applies stratified splitting (**70% train / 15% val / 15% test**).
4. **Normalization & Augmentation:** Resizes to `224x224`, applies model-specific scaling (`[0, 1]` for Basic CNN; `[-1, 1]` for MobileNetV2), and skips normalization/augmentation when `--already-preprocessed` is set.

## 9. Model Architectures
- **Basic CNN (`cnn`):** 3 Conv2D + BatchNormalization + ReLU + MaxPooling2D blocks, GlobalAveragePooling2D, Dense(128), Dropout(0.4), Softmax output.
- **MobileNetV2 (`mobilenet_v2`):** Pretrained ImageNet backbone (initially frozen) with GlobalAveragePooling2D, Dropout(0.3), Dense(128), Softmax output, plus optional fine-tuning.

## 10. Training Instructions

Run a quick synthetic smoke test first (no dataset or ImageNet download required):
```powershell
python -m src.train --smoke-test --model cnn
```

Train the **Basic CNN** model:
```powershell
python -m src.train --model cnn --epochs 15 --batch-size 32 --lr 0.001
```

Train the **MobileNetV2** transfer learning model:
```powershell
python -m src.train --model mobilenet_v2 --epochs 15 --batch-size 32 --lr 0.001
```

Optional fine-tuning for MobileNetV2:
```powershell
python -m src.train --model mobilenet_v2 --epochs 15 --fine-tune-epochs 5 --batch-size 32
```

## 11. Evaluation Instructions
Evaluate the saved best checkpoint (`models/best_model.keras`) on the held-out test set:
```powershell
python -m src.evaluate
```
Outputs are saved to `outputs/reports/` (`evaluation_report.json`, `evaluation_summary.md`) and `outputs/graphs/` (`training_accuracy.png`, `training_loss.png`, `confusion_matrix.png`, and `roc_curve.png` for binary tasks).

## 12. Prediction Instructions
Run CLI prediction on a single image:
```powershell
python -m src.predict path\to\image.jpg
```

## 13. Streamlit Application Instructions
Launch the interactive dashboard:
```powershell
streamlit run app/streamlit_app.py
```

## 14. Troubleshooting
- **PowerShell activation blocked:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and retry `.\.venv\Scripts\Activate.ps1`.
- **TensorFlow not detecting GPU on Windows:** Native TensorFlow `>=2.11` is CPU-only on Windows. Use WSL2 (Ubuntu) if GPU training is needed.
- **Out of Memory during training:** Reduce `--batch-size` (e.g., `--batch-size 16` or `8`).
- **Ambiguous dataset error:** Ensure images are organized into class subfolders or provide `--csv-path`.

## 15. Future Improvements
- Hyperparameter tuning (KerasTuner / Optuna)
- Grad-CAM explainability heatmaps in Streamlit
- Post-hoc probability calibration (temperature scaling)
- Docker / cloud deployment (Hugging Face Spaces or Streamlit Community Cloud)
