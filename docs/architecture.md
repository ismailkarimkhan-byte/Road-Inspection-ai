# System Architecture

## 1. Overview

The project is one Python codebase with two separate ways of running it:

1. **Offline pipeline (scripts):** download → prepare data → train/evaluate models. Slow, run explicitly.
2. **Interactive application (Streamlit):** load an already-trained model → analyse images → store inspections → produce reports. It never trains.

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (scripts/)"]
        A[RDD2022 on figshare<br/>13 GB zip] -->|HTTP range requests<br/>download_rdd2022.py| B[data/raw<br/>VOC XML + JPG]
        B -->|prepare_dataset.py<br/>VOC→YOLO, dHash groups,<br/>leakage-aware split| C[data/processed<br/>rdd_combined_v1]
        C -->|train_hog_svm.py| D[models/hog_svm<br/>HOG + LinearSVC]
        C -->|train_detector.py<br/>YOLO11n transfer learning| E[models/detector/runs<br/>best.pt]
        E -->|evaluate_detector.py<br/>test split, once| F[test_evaluation.json]
        E -->|deploy_detector.py| G[models/detector/best.pt<br/>+ deployed.json]
    end

    subgraph App["Streamlit application (app.py, app_pages/)"]
        U[User uploads photo] --> V[image_io<br/>validate & decode]
        V --> W[inference<br/>YoloDetector]
        G --> W
        W --> X[draw boxes, counts]
        X --> Y[service<br/>save files]
        Y --> Z[(SQLite<br/>inspections.db)]
        Z --> R[reports<br/>HTML / CSV]
        V --> L[processing lab<br/>OpenCV operations]
        D -.metrics.-> M[evaluation page]
        F -.metrics.-> M
    end
```

## 2. Modules

| Package | Responsibility | Key files |
|---|---|---|
| `src/config.py` | Load and validate `config/default.yaml`; resolve paths; `ROAD_AI_CONFIG` override | |
| `src/data/` | Remote zip access, VOC parsing, YOLO conversion, near-duplicate grouping, splits | `remote_zip.py`, `remote_scan.py`, `voc.py`, `splits.py`, `prepare.py` |
| `src/processing/` | Safe image loading; 12 OpenCV operations with explanations; pipelines | `image_io.py`, `operations.py`, `pipeline.py` |
| `src/ml/` | Patch rules, HOG features, SVM model, patch datasets | `patches.py`, `hog_svm.py`, `dataset.py` |
| `src/detection/` | Device selection with GPU self-test; YOLO training wrapper; inference | `device.py`, `train.py`, `inference.py` |
| `src/evaluation/` | Box matching for error analysis | `matching.py` |
| `src/database/` | SQLite schema v1 and repository | `repository.py` |
| `src/inspection/` | Inspection workflow; the single source of limitation statements | `service.py`, `limitations.py` |
| `src/reports/` | Self-contained HTML report, CSV export | `report.py` |
| `src/ui/` | Streamlit-independent helpers; cached resources | `helpers.py`, `resources.py` |
| `app.py`, `app_pages/` | Seven Streamlit pages | |
| `scripts/` | Command-line entry points for every offline step | |
| `tests/` | Unit tests (fast, mocked) and `tests/smoke/` (real model/data, `-m smoke`) | |

## 3. Data model (SQLite, schema v1)

```mermaid
erDiagram
    INSPECTIONS ||--o{ DETECTIONS : has
    INSPECTIONS {
        int id PK
        text created_at
        text location "user-entered, optional"
        text notes "user-entered, optional"
        text image_path
        text annotated_path
        text image_sha256
        int image_width
        int image_height
        text model_version "file stem + SHA-256 prefix"
        text device
        real confidence_threshold
        real iou_threshold
        real inference_ms
        int detection_count
    }
    DETECTIONS {
        int id PK
        int inspection_id FK
        text class_code
        real confidence
        real x1
        real y1
        real x2
        real y2
    }
```

AI output (`detections`) and human input (`location`, `notes`) are kept separate. The UI can edit only the human fields. `schema_version` allows the Portfolio Edition to add road sections and engineer reviews through migrations.

## 4. Key design decisions

| Decision | Why | Record |
|---|---|---|
| Range-request download of single countries | 13 GB archive, slow throttled server | D-004, KI-011 |
| 256-bit dHash grouping before splitting | Same locations recur; prevents leakage | D-010 |
| Only official 4 classes; exclusions counted | Label map defines D00/D10/D20/D40 | D-009 |
| CPU training | GPU thermally throttled to 139 MHz | KI-003, docs/phase5_training_timing.md |
| Model version = SHA-256 of weights | Every saved inspection is traceable to an exact model | `inference.py` |
| Limitations text in one module | UI and reports cannot drift apart | `limitations.py` |
| App bound to localhost, no usage stats, local processing | Privacy | `.streamlit/config.toml` |

## 5. Security and safety measures

- Uploads are validated by decoding their content, not by extension, with size and pixel limits.
- Uploaded file names are recorded but never used as paths. Files are stored under generated folder names.
- All SQL is parameterised. Constraints reject invalid confidences and thresholds, and failed saves roll back and remove orphan files.
- Deletion removes only folders inside the configured inspections directory.
- Report HTML escapes all user text.
