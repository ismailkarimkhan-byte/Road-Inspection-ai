# Installation, Usage and Testing Guide

Tested on Windows 11, Python 3.13.6, 16 GB RAM (2026-10-25).

## 1. Requirements

- Windows 10/11 64-bit (other platforms should work but are untested)
- **Python 3.13** (64-bit) and Git
- About 6 GB of disk space for the environment, plus about 1.3 GB per downloaded RDD2022 subset (zip + extracted) and about 1.2 GB for the processed dataset
- An internet connection for installation and the dataset download
- A GPU is optional. Everything runs on the CPU.

## 2. Install

```powershell
git clone <repository> "Road Inspection AI"
cd "Road Inspection AI"
py -3.13 -m venv .venv
$env:PIP_CACHE_DIR = "$PWD\.pip-cache"
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_environment.py
```

> If `python` opens the Microsoft Store, use `py -3.13` or the full path, as above. After setup, always use `.venv\Scripts\python.exe`.

`check_environment.py` prints package versions and runs a real GPU test. If the GPU is unusable, the project falls back to the CPU automatically.

## 3. Reproduce the data and models

All commands are run from the project folder with `.venv\Scripts\python.exe`.

| Step | Command | Time measured on the development laptop |
|---|---|---|
| Download subsets (≈ 1.16 GB) | `scripts\download_rdd2022.py India China_MotorBike United_States` | 1–3 h (server-limited) |
| Inspect annotations | `scripts\inspect_annotations.py India` (per country) | < 1 min |
| Build the dataset | `scripts\prepare_dataset.py --countries India China_MotorBike United_States --name rdd_combined_v1` | ≈ 10 min |
| Check labels visually | `scripts\visualize_labels.py --name rdd_combined_v1` | < 1 min |
| HOG+SVM baseline | `scripts\train_hog_svm.py --dataset rdd_combined_v1` | ≈ 12 min |
| Per-country baseline results | `scripts\hog_svm_per_country.py --run models\hog_svm\<run> --dataset rdd_combined_v1` | < 1 min |
| Train the detector | `scripts\train_detector.py --dataset rdd_combined_v1 --epochs 20 --imgsz 512 --batch 8 --device cpu` | ≈ 21–29 h on CPU; stage 2 fine-tuning at 640 px: ≈ 15 h (full command in the README) |
| Resume after interruption | `scripts\train_detector.py --resume models\detector\runs\<run>` | |
| Test-set evaluation | `scripts\evaluate_detector.py --run models\detector\runs\<run> --dataset rdd_combined_v1` | to be measured |
| Make it the app's model | `scripts\deploy_detector.py --run models\detector\runs\<run>` | seconds |

Downloads resume automatically if interrupted: run the same command again.

## 4. Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The first analysis after starting loads and warms up the model, which takes a few seconds.

## 5. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest                 # fast unit tests (no real data/model needed)
.\.venv\Scripts\python.exe -m pytest -m smoke        # slow: real GPU/CPU, real training, real model end-to-end
```

| Suite | What it covers |
|---|---|
| `test_config`, `test_device` | Configuration validation; GPU/CPU selection, including a simulated unsupported GPU |
| `test_image_io`, `test_operations` | Image validation (corrupt, oversized, disguised files); all 12 OpenCV operations |
| `test_voc`, `test_splits`, `test_prepare`, `test_remote_zip` | Annotation conversion, leakage-aware splitting, dataset build, resumable downloader |
| `test_hog_svm`, `test_ml_dataset` | Patch rules, HOG features, SVM training and saving |
| `test_detection_train`, `test_inference`, `test_matching` | Training settings, detection parsing, thresholds, empty detections, missing or corrupt weights, error-analysis matching |
| `test_repository`, `test_inspection_and_reports`, `test_deploy` | SQLite CRUD and injection safety; saving and deleting inspections; reports; deployment |
| `test_ui_helpers`, `test_app_pages` | Every Streamlit page rendered headlessly against a temporary database |
| `smoke/` | Real CUDA/CPU, real 1-epoch training, crash-and-resume, real model end-to-end |

Unit tests use small synthetic fixtures and fake models. They never need the dataset or a trained model, and never write to the real database.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Python was not found" | Store alias. Use `py -3.13` or `.venv\Scripts\python.exe` |
| App shows "Connection error" | The Streamlit server was stopped; start it again (§4) |
| "No detector weights are available" | Train and deploy a model (§3), or select a run in the sidebar |
| GPU training slower than expected | Check `nvidia-smi` for "SW Thermal Slowdown"; train on CPU or improve cooling |
| Download very slow | figshare throttles each connection; the downloader already uses 16 connections and resumes |
