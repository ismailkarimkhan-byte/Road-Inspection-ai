# Intelligent Road Inspection and Damage Assessment for Pakistani Roads

University project for **DSCS-453 Artificial Neural Network & Deep Learning**, The Islamia University of Bahawalpur (Department of Data Science).
Student: Ismail Karim Khan · Instructor: M. Sohail Sajid.

> **Status:** **University Edition v1.0** is complete and verified (see [docs/completion_checklist.md](docs/completion_checklist.md)). Detector (fine-tuned at 640 px, `best-ecdf1d968141`) test mAP@50 0.540 (India 0.279); on 26 new photos from One Unit, Bahawalpur, 16/17 damaged-road photos flagged and 8/9 sound ones left clean. Report: `docs/report/`. Slides: `docs/presentation/`; per-subject decks and presenter's guides (DIP, ML, DL): `docs/presentation/subjects/`. Pending: instructor approval of the title, student review.
> The working title is pending instructor approval.

The system combines four subjects:

| Subject | Component |
|---|---|
| Digital Image Processing | OpenCV processing laboratory (CLAHE, blur, Canny, thresholding, morphology) |
| Classical Machine Learning | HOG features + SVM patch classifier (baseline) |
| Deep Learning | YOLO object detector, fine-tuned with PyTorch on RDD2022 |
| Computer Vision | Road-damage detection with bounding boxes, classes, confidence and counts |

Damage classes (RDD2022): **D00** longitudinal crack, **D10** transverse crack, **D20** alligator crack, **D40** pothole.

## Installation (Windows, PowerShell)

Requirements: Python **3.13** (64-bit), Git, ~6 GB free disk space for the environment.

> On this machine the bare `python` command opens a Microsoft Store shortcut. Use `py -3.13` (or the full path to Python 3.13) to create the environment, then always use `.venv\Scripts\python.exe`.

```powershell
cd "G:\Python\Road Inspection AI"
py -3.13 -m venv .venv
$env:PIP_CACHE_DIR = "$PWD\.pip-cache"      # keeps the pip cache off drive C:
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 12.6 build of PyTorch (works on CPU-only machines too). For a smaller CPU-only install, replace the `--extra-index-url` line in `requirements.txt` with `https://download.pytorch.org/whl/cpu`.

### Check the environment

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

This prints package versions and runs a real computation on the GPU. If the GPU is unusable the project automatically falls back to the CPU.

### Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The app is bound to this computer only, sends no usage statistics, and processes images locally. It never trains models. If no trained detector exists yet, the Analyse page explains how to provide one, and the other pages still work.

Pages: Overview · Analyse road image · Saved inspections · Reports (HTML/CSV) · Image-processing lab · Model evaluation · Model & limitations.

### Train the detector (separately from the app)

```powershell
.\.venv\Scripts\python.exe scripts\train_detector.py --dataset rdd_combined_v1 --epochs 20 --imgsz 512 --batch 8 --device cpu
# then fine-tune (stage 2 of the deployed model):
.\.venv\Scripts\python.exe scripts\train_detector.py --dataset rdd_combined_v1 --model models/detector/runs/combined_v1_yolo11n_512_cpu_e20/weights/best.pt --epochs 10 --imgsz 640 --batch 8 --device cpu --optimizer AdamW --lr0 0.0003 --close-mosaic 5 --warmup-epochs 1 --name finetune_640_e10
.\.venv\Scripts\python.exe scripts\train_detector.py --resume models\detector\runs\<run name>   # after an interruption
```

### Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest            # fast unit tests
.\.venv\Scripts\python.exe -m pytest -m smoke   # slow tests needing real data/models
```

## Project layout

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full structure, schedule and dependency strategy, and [DECISIONS.md](DECISIONS.md) for the reasoning behind technical choices.

## Data and licences

- **RDD2022** — Arya et al., CC BY 4.0, DOI [10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1). Not stored in this repository.
- **Ultralytics YOLO** — AGPL-3.0. Suitable for academic and open-source use; closed-source commercial use requires a separate licence.

## Limitations

RDD2022 contains no Pakistani roads, so accuracy measured on it is **not** validated performance on Pakistani roads. Model predictions are visual pattern detections, not engineering diagnoses; they cannot establish road age, physical size, structural safety or engineering severity.
