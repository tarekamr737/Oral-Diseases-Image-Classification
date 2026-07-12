# Oral Diseases Image Classification

Build, compare, and deploy image classifiers for six dental/oral conditions:

- Caries
- Calculus
- Gingivitis
- Tooth Discoloration
- Ulcers
- Hypodontia

This project is focused on image classification. The included bounding-box annotations are useful for inspection or optional cropping experiments, but object-detection metrics are not part of the core workflow.


<img width="1920" height="1080" alt="Screenshot 2026-07-12 182139" src="https://github.com/user-attachments/assets/b7cc43b8-187a-4a29-8349-f6d13e31b70c" />

<img width="1920" height="1080" alt="Screenshot 2026-07-12 182206" src="https://github.com/user-attachments/assets/b039c36d-5f0b-467e-b534-8a0d3524c3a0" />

<img width="1920" height="1080" alt="Screenshot 2026-07-12 182223" src="https://github.com/user-attachments/assets/a57071b8-71e2-4752-a4ac-c89ae9ae10bb" />

## Current Dataset State

The downloaded dataset is present in the workspace with inconsistent source folder names such as `Data caries`, `Mouth Ulcer`, `hypodontia`, and `Tooth Discoloration`. The preparation script stages clean class folders under `data/raw/` and creates stratified train/validation/test folders.

Known pre-generated augmentation preview folders are excluded from the primary experiment because original-image IDs are unavailable. Exact SHA256 deduplication also removes same-class copies and conflicting cross-label copies from generated staging. The final cleaned split contains 3,507 images: 2,453 train, 523 validation, and 531 test.

The YOLO annotation dataset is kept as optional metadata for analysis. It contains labels for a subset of classes and is not used as the default classification split.

## Project Structure

```text
app/                 Streamlit app and prediction helpers
data/raw/            Clean staged class folders, generated locally
data/processed/      Generated metadata such as class names
data/train/          Training split, generated locally
data/val/            Validation split, generated locally
data/test/           Test split, generated locally
models/              Saved model artifacts
notebooks/           Experiment notebooks
reports/figures/     Generated plots
reports/metrics/     Generated metrics and audit reports
scripts/             Reproducible data and training scripts
```

Large datasets and training checkpoints are intentionally ignored by Git. The selected deployment checkpoint, `models/best_model/best_model.keras`, is kept so the Streamlit app can run after deployment.

## Setup

Create a fresh environment with Python 3.11, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset Audit

Run the audit before splitting:

```bash
python scripts/audit_dataset.py
```

Outputs:

- `reports/metrics/dataset_audit.json`
- `reports/metrics/class_distribution.csv`
- `reports/figures/class_distribution.png`
- `reports/figures/sample_images_grid.png`

## Prepare Splits

Stage clean class folders and create a 70/15/15 split:

```bash
python scripts/prepare_dataset.py --rebuild --link-mode hardlink
```

Use `--link-mode copy` if hard links are not available on your filesystem.
Known pre-generated preview augmentation folders are excluded by default because
their source-image IDs are unavailable. Use
`--include-pregenerated-augmentation` only for a documented comparison experiment.

Audit the generated splits for byte-identical leakage:

```bash
.venv\Scripts\python.exe scripts\check_split_leakage.py
```

## Train Custom CNN

After installing dependencies, train the custom CNN baseline:

```bash
.venv\Scripts\python.exe scripts\train_custom_cnn.py --epochs 30 --batch-size 32
```

Outputs:

- `models/custom_cnn/custom_cnn_best.keras`
- `models/custom_cnn/model_summary.txt`
- `reports/metrics/custom_cnn_metrics.json`
- `reports/metrics/custom_cnn_history.json`
- `reports/figures/custom_cnn_accuracy.png`
- `reports/figures/custom_cnn_loss.png`
- `reports/figures/custom_cnn_confusion_matrix.png`

The custom CNN includes the pixel rescaling layer inside the model, so the Streamlit app sends RGB 224 x 224 float pixels in the same 0-255 range used during training.

## Train Pretrained Models

Train a transfer-learning model with one of `mobilenetv2`, `resnet50`, or `efficientnetb0`:

```bash
.venv\Scripts\python.exe scripts\train_pretrained.py resnet50 --head-epochs 5 --fine-tune-epochs 2 --fine-tune-layers 20 --batch-size 32
```

The script saves the model checkpoint, training history, metrics JSON, model summary, accuracy/loss curves, and confusion matrix for the selected backbone.

## Hyperparameter Tuning

Run the bounded random-search tuning workflow:

```bash
.venv\Scripts\python.exe scripts\run_hyperparameter_tuning.py --trials-per-model 2 --tune-head-epochs 2 --tune-fine-epochs 1 --final-head-epochs 3 --final-fine-epochs 1 --max-train-samples-per-class 100 --max-val-samples-per-class 40
```

Outputs:

- `reports/metrics/tuning_results.csv`
- `reports/metrics/best_hyperparameters.json`
- `reports/metrics/tuned_model_comparison.csv`
- `reports/metrics/tuning/*_tuned_metrics.json`
- `models/tuning/*/*_tuned_best.keras`

The tuning pass uses validation macro F1 for model selection and keeps the held-out test split reserved for final tuned-model evaluation.

## Compare and Select Best Model

After all baseline and tuned model metrics exist, generate comparison tables/figures and copy the selected checkpoint into `models/best_model/`:

```bash
.venv\Scripts\python.exe scripts\compare_models.py
```

Current held-out test results:

| Model | Accuracy | Macro F1 | Avg Inference | Model Size |
|---|---:|---:|---:|---:|
| EfficientNetB0 tuned | 0.9021 | 0.8076 | 16.6 ms | 26.6 MB |
| ResNet50 | 0.8644 | 0.7760 | 24.6 ms | 158.8 MB |
| EfficientNetB0 | 0.8343 | 0.7606 | 12.3 ms | 26.6 MB |
| ResNet50 tuned | 0.8606 | 0.7599 | 32.9 ms | 109.6 MB |
| MobileNetV2 tuned | 0.8550 | 0.7518 | 16.2 ms | 10.4 MB |
| MobileNetV2 | 0.8230 | 0.7449 | 10.1 ms | 18.4 MB |
| Custom CNN | 0.6761 | 0.5470 | 4.2 ms | 1.0 MB |
| Custom CNN tuned | 0.3522 | 0.1092 | 5.3 ms | 0.7 MB |

The tuned EfficientNetB0 checkpoint is the selected deployment model because it has the highest test macro F1 and accuracy among the evaluated candidates.

## Notebooks

The notebooks in `notebooks/` are reproducible companion artifacts generated by:

```bash
.venv\Scripts\python.exe scripts\create_project_notebooks.py
```

They were executed successfully with `jupyter nbconvert`. Expensive rebuild/training cells are guarded with `RUN_EXPENSIVE = False` so the notebooks can be reviewed without accidentally retraining every model.

## Streamlit App

After selecting the best model in `models/best_model/best_model.keras`, run:

```bash
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

The app is for educational and research use only. It does not provide a medical diagnosis; clinical decisions should be made by a qualified dentist or healthcare professional.

The current app accepts one or more JPG/PNG uploads, displays the selected model metadata, shows confidence bands, and reports top-three class probabilities for each valid image.

## Streamlit Community Cloud Deployment

Use the GitHub repository:

```text
https://github.com/tarekamr737/Oral-Diseases-Image-Classification
```

Community Cloud settings:

```text
Repository: tarekamr737/Oral-Diseases-Image-Classification
Branch: master
Main file path: app/streamlit_app.py
Python version: 3.11 recommended
Secrets: none required
```

The root `requirements.txt` supports the full training and notebook workflow. The app-level `app/requirements.txt` is intentionally smaller so Streamlit Community Cloud installs only the packages needed for inference.

Deployment link: https://oral-diseases-image-classification.streamlit.app/
