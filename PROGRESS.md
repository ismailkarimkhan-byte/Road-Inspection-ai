# Progress

Status labels: Not started · In progress · Blocked · Implemented · Tested · Verified

## Current state (2026-10-23)

| Area | Status |
|---|---|
| Phase 0 — environment audit | **Verified** (`docs/phase0_environment_audit.md`) |
| Phase 1 — git, `.venv`, dependencies | **Verified** |
| GPU (MX230) usable by PyTorch | **Verified** (`docs/phase1_gpu_benchmark.md`) |
| Config loading (`src/config.py`) | Tested |
| Device selection + CPU fallback (`src/detection/device.py`) | Tested (unit, mocked) + verified (smoke, real GPU) |
| Safe image loading (`src/processing/image_io.py`) | Tested |
| Streamlit | Not started (installs in Phase 6) |
| Dataset download (India, 527 MB) | **In progress** — detached process, log `outputs/logs/download_india.log`; resume with `.venv\Scripts\python.exe scripts\download_rdd2022.py India` |
| Downloader (`src/data/remote_zip.py`) | Tested (mocked server: segments, retries, resume, CRC) |
| VOC parser / YOLO converter (`src/data/voc.py`) | Tested |
| Near-duplicate grouping + splits (`src/data/splits.py`) | Tested |
| Preparation pipeline (`src/data/prepare.py`, `scripts/prepare_dataset.py`) | Tested on synthetic data; not yet run on real data |
| Image-processing lab, HOG/SVM, detector, app, DB, reports | Not started |

Tests: `pytest` → 53 passed; `pytest -m smoke` → 4 passed.

## Log

### 2026-10-23 — Phase 2 (in progress)
- Found each country is a separate *stored* zip inside the 13 GB archive (India 0.53 GB, Norway 10.6 GB).
- figshare throttles per connection (~8 KB/s); built a 16-connection segmented, resumable, CRC-verified downloader. India download running (~3 h estimated).
- Implemented VOC parsing, YOLO conversion (exclusions counted), dHash near-duplicate grouping, deterministic group-level splits (70/15/15, seed 42), preparation pipeline, label visualisation script.
- Bugs found by tests and fixed: missing retries when reading the remote zip index; doubled country prefix in image keys.

### 2026-10-23 — Phase 1
- `git init` (branch `main`); committed Phase 0 docs.
- Created `.venv` with Python 3.13.6; pip cache redirected to `.pip-cache/` on G:.
- Installed core stack, then torch 2.14.1+cu126 / torchvision 0.29.1+cu126 (one network interruption; pip resumed successfully), then ultralytics 8.4.184 with torch pinned via a constraints file. `pip check`: no broken requirements.
- Verified MX230 support (sm_61 in build; CUDA, cuDNN, AMP tests pass).
- Benchmarked YOLO11n training steps CPU vs GPU.
- Disabled Ultralytics analytics (`sync=False` in `%APPDATA%\Ultralytics\settings.json`).
- Added config, device selection, image I/O modules, unit + smoke tests, environment and benchmark scripts, README, requirements files.

### 2026-10-23 — Phase 0
- Environment audit; RDD2022 metadata verified via figshare API. No installs.

## Next action
When `outputs/logs/download_india.log` shows "Extracted": inspect real XMLs (class names incl. any beyond D00–D40, box sizes, image sizes), run `scripts/prepare_dataset.py --countries India --name rdd_india_v1`, check `summary.json`, run `scripts/visualize_labels.py`, write `docs/dataset.md`, commit.
