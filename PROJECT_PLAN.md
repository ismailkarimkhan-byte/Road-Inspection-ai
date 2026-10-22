# Project Plan — Intelligent Road Inspection and Damage Assessment for Pakistani Roads

**Course:** DSCS-453 Artificial Neural Network & Deep Learning — The Islamia University of Bahawalpur
**Instructor:** M. Sohail Sajid · **Student:** Ismail Karim Khan
**Target completion:** 19 November 2026 (plan written 23 October 2026, i.e. ~4 weeks)
**Title status:** Working title — **not yet approved** by the instructor as a replacement for the registration-form title.

## Delivery stages

1. **Stage A — University Edition** (priority). Must be complete, tested and verified.
2. **Stage B — Portfolio Edition.** Only after Stage A is stable.

## Phases and schedule (Stage A)

| # | Phase | Target dates | Status |
|---|---|---|---|
| 0 | Environment and project audit | 23 Oct | Verified |
| 1 | Git, `.venv`, staged installs, CUDA check, scaffold, config, first tests | 23–25 Oct | Verified (23 Oct) |
| 2 | Dataset subset download (range-extract), inspection, VOC→YOLO conversion, splits, leakage checks | 25–29 Oct | Not started |
| 3 | OpenCV image-processing laboratory + tests | 28–30 Oct | Not started |
| 4 | HOG + SVM patch-classification baseline + evaluation | 30 Oct – 3 Nov | Not started |
| 5 | YOLO detector (transfer learning, small subset), training, evaluation, error analysis | 31 Oct – 8 Nov | Not started |
| 6 | Streamlit app, SQLite records, reports | 5–11 Nov | Not started |
| 7 | Academic report, slides, demo script | 10–16 Nov | Not started |
| 8 | Final testing, handover, checkpoint | 16–19 Nov | Not started |
| 9 | Portfolio features (Stage B) | After Stage A is verified | Not started |

Phases 3/4 and 5 overlap deliberately: detector training can run in the background while other modules are built.

## Proposed folder structure

```
Road Inspection AI/
├── app.py                    Streamlit entry point
├── pages/                    Streamlit multipage screens
├── config/                   default.yaml (paths, thresholds, training settings)
├── src/
│   ├── config.py             config loading + path resolution
│   ├── data/                 RDD2022 download/extract, VOC parsing, YOLO conversion, splits
│   ├── processing/           OpenCV operations (lab)
│   ├── ml/                   HOG features, patch sampling, SVM train/infer
│   ├── detection/            YOLO train/infer wrappers, device selection
│   ├── evaluation/           metrics, error analysis
│   ├── inspection/           inspection workflow (image → detections → record)
│   ├── database/             SQLite schema + repository functions
│   └── reports/              report generation (Markdown/HTML/PDF)
├── scripts/                  CLI entry points (prepare_data, train_svm, train_yolo, evaluate)
├── tests/                    unit/ (fast, mocked) + smoke/ (real model, opt-in)
├── docs/                     methodology, architecture, audit, report, slides
├── data/        (git-ignored) raw/ and processed/ datasets
├── models/      (git-ignored) trained weights
├── outputs/     (git-ignored) runs, reports, inspection images
└── PROJECT_PLAN.md, PROGRESS.md, CHANGELOG.md, KNOWN_ISSUES.md, DECISIONS.md, README.md
```

## Staged dependency strategy

All installs go into the project-local `.venv` (Python 3.13.6). The pip cache is redirected to `G:` because C: has only ~20 GB free.

| Stage | Packages | When |
|---|---|---|
| 1 | numpy, opencv-python-headless, pillow, pyyaml, pytest | Phase 1 |
| 2 | pandas, matplotlib, scikit-learn, scikit-image | Phase 1 |
| 3 | torch + torchvision (`cu126` index), then a CUDA/Pascal test | Phase 1 — ~2.5–3 GB download |
| 4 | ultralytics (pinned, without letting it replace torch) | Phase 1 / 5 |
| 5 | streamlit, reportlab or similar | Phase 6 |

Exact versions are pinned in `requirements.txt` after each stage is installed and tested.

## Dataset strategy

- Range-extract a **single country first (India, 7,706 labelled images)** from the remote zip — closest visual analogue to South Asian roads, though not a validation on Pakistani roads.
- Begin training on a further subset (~2,000–3,000 images) to fit the hardware; scale up only if time and measurements allow.
- Deterministic, image-level splits (train/val/test) carved from the labelled `train` folder; near-duplicate check with perceptual hashing.
- Raw files preserved untouched under `data/raw/`.

## Hardware strategy

- Primary detector: YOLO nano-sized model, `imgsz` 640 (or 512), batch 4–8, AMP if supported, small epoch count first.
- If CUDA does not work on the MX230: train on CPU at reduced scale (fewer images/epochs, `imgsz` 416–512) and document it honestly. A free cloud GPU (e.g. Colab/Kaggle) is an option **only with your approval** (it uploads dataset images, which are public CC BY 4.0 data, not private images).
- CPU inference is always supported.

## Backup and version control

- `git init` in the project folder (Phase 1), with `.gitignore` excluding `.venv/`, `data/`, `models/`, `outputs/`.
- Commit at each milestone; tag known-good points (`v0.1-scaffold`, `v1.0-university`, …).
- Optional: a private GitHub remote for off-machine backup — requires your decision/account.
- Trained weights (not in git) will be copied to a dated folder in `models/` with a manifest; an off-machine copy is your choice.
