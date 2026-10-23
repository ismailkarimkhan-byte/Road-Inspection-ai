# Progress

Status labels: Not started · In progress · Blocked · Implemented · Tested · Verified

## Current state (2026-10-23)

| Area | Status |
|---|---|
| Phase 0 — environment audit | **Verified** (`docs/phase0_environment_audit.md`) |
| Phase 1 — git, `.venv`, dependencies, GPU | **Verified** (`docs/phase1_gpu_benchmark.md`) |
| Phase 2 — India dataset | **Verified**: downloaded and CRC-checked, inspected, converted, split (`data/processed/rdd_india_v2`), labels checked visually (`docs/dataset.md`) |
| Phase 2 — D10 scarcity (KI-012) | **Resolved**: US + China_MotorBike added → `rdd_combined_v1` (14,488 images, D10 = 4,459) |
| Phase 4 — HOG + SVM baseline | **Verified**: trained and evaluated; test macro-F1 0.56 (5-way patch classification); per-country + error analysis in `docs/methodology_classical_ml.md` |
| Phase 3 — OpenCV image-processing lab | **Tested** (51 tests); checked on synthetic + 2 real photos (`docs/methodology_image_processing.md`); UI page in Phase 6 |
| Config, device selection, image I/O | Tested; device verified on real GPU |
| Phase 5 — YOLO detector | **In progress**: training wrapper + resume implemented and smoke-tested; timing trials done (GPU thermally throttled; CPU ~61 min/epoch est.); full run awaiting decision |
| Phase 6 — Streamlit app, SQLite, reports | Not started |

Tests: `pytest` → 110 passed; `pytest -m smoke` → 4 passed.

## Log

### 2026-10-23 — Phase 5 timing trials
- `src/detection/train.py` + `scripts/train_detector.py` (config-driven, `--resume`); unit tests + smoke tests (real 1-epoch CPU training; real crash-and-resume).
- Pretrained YOLO11n downloaded to `models/pretrained/` (5.6 MB, AGPL-3.0).
- GPU trial: SW thermal slowdown holds the MX230 at 139 MHz (target 75 °C) → 0.87 s/img. CPU trial: 0.33 s/img; ~61 min/epoch projected.

### 2026-10-23 — Combined dataset and Phase 4
- Downloaded China_MotorBike (192 MB) and United_States (444 MB); CRC verified; annotations clean; D10 counts matched remote-scan estimates.
- Built `rdd_combined_v1` (10,142 / 2,174 / 2,172). Grouping checked visually on US/China groups (same street / same cracks).
- HOG + LinearSVC patch baseline: India-only macro-F1 0.49 (D10 0.00); combined macro-F1 0.56 (D10 0.53). Per-country analysis shows no degradation on India. Main confusers: lane markings → D00; D20 ↔ D00.
- Fixes: OpenCV 5 lacks HOGDescriptor → scikit-image HOG; C grid lowered (D-012); test fixture box coordinates.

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
User decision on the full detector run (docs/phase5_training_timing.md): CPU ~20 epochs (~20 h, resumable) is the recommended default. Meanwhile, Phase 6 (Streamlit app, SQLite, reports) can be built in parallel, since it is light on CPU.
