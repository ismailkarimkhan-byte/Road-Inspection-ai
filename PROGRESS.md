# Progress

Status labels: Not started · In progress · Blocked · Implemented · Tested · Verified

## Current state (2026-10-23)

| Area | Status |
|---|---|
| Phase 0 — environment audit | **Verified** (`docs/phase0_environment_audit.md`) |
| Phase 1 — git, `.venv`, dependencies, GPU | **Verified** (`docs/phase1_gpu_benchmark.md`) |
| Phase 2 — India dataset | **Verified**: downloaded and CRC-checked, inspected, converted, split (`data/processed/rdd_india_v2`), labels checked visually (`docs/dataset.md`) |
| Phase 2 — D10 scarcity (KI-012) | **Blocked on decision**: remote class scan of other countries in progress |
| Phase 3 — OpenCV image-processing lab | **Tested** (51 tests); checked on synthetic + 2 real photos (`docs/methodology_image_processing.md`); UI page in Phase 6 |
| Config, device selection, image I/O | Tested; device verified on real GPU |
| Phase 4 — HOG + SVM baseline | Not started |
| Phase 5 — YOLO detector | Not started |
| Phase 6 — Streamlit app, SQLite, reports | Not started |

Tests: `pytest` → 110 passed; `pytest -m smoke` → 4 passed.

## Log

### 2026-10-23 — Phase 2 completed for India; Phase 3
- India.zip (526.7 MB) downloaded over ~2 h via 16-connection segmented downloader; CRC verified; 7,706 labelled images extracted.
- Inspection: 10 labels present (6 excluded, D-009); D10 only 68 boxes; 51 % images without boxes; data structurally clean.
- First split (v1, 64-bit dHash ≤ 6) was unbalanced (val = 55) because of transitive chaining. Diagnosed with distance analysis and visual pair checks; switched to 256-bit dHash ≤ 50 with large groups forced to train (v2: 5,395 / 1,156 / 1,155). Residual similarity measured and documented.
- Visual label check: boxes align with visible damage.
- Phase 3 lab built (12 operations, pipeline, demo); real-photo observations documented.
- Bugs found by tests and fixed: missing retries in remote index reads; doubled country prefix; large-group rule forcing all singletons to train on small datasets.
- Built `scripts/scan_remote_classes.py` to count other countries' classes from their XMLs without downloading images.

### 2026-10-23 — Phase 1
- git, `.venv` (Python 3.13.6), torch 2.14.1+cu126 (MX230 sm_61 verified), ultralytics 8.4.184; benchmarks; config/device/image I/O modules.

### 2026-10-23 — Phase 0
- Environment audit; RDD2022 metadata verified via figshare API.

## Next action
1. Read `outputs/logs/remote_scan.log` (D10 counts in Czech, United_States, China_MotorBike, Japan). Recommend a country to add, or decide to report D10 as unsupported (user decision).
2. Phase 4: HOG + SVM patch-classification baseline on `rdd_india_v2` (patches from the same split assignment).
