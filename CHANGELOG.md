# Changelog

## [Unreleased]

### Fixed — 2026-11-06
- Large phone photos lost thin cracks when shrunk in one bilinear step (D-017). They are now area-averaged first. Dataset results are unaffected.

### Added — 2026-11-06
- Tested an optional 1280 px mode for phone photos under a pre-registered rule (D-015). Rejected: validation mAP@50 0.557 → 0.305. `--out` option on `scripts/compare_models.py`; result recorded in the report, slide notes and `docs/local_check.md`.

## [v1.1] — 2026-11-06

Detector fine-tuned at 640 px and deployed as `best-ecdf1d968141` under the pre-registered rule D-014 (val mAP50-95 0.254 → 0.276; test mAP50 0.502 → 0.540, mAP50-95 0.245 → 0.273). India did not clearly improve; the cracked local road is still missed at conf 0.25.

### Added
- `scripts/compare_models.py`; `--imgsz` on `scripts/evaluate_detector.py`; power-state warning and `on_mains` in `scripts/benchmark_inference.py`; report §10.3 stage comparison; slide "Retraining at 640 px" (deck 20 slides).

### Fixed
- Model evaluation page now opens on the deployed run instead of the most recently modified folder.
- The app runs a run's weights at the size they were trained at, so choosing an older run in the sidebar is not mismatched.

### Changed
- App input size 512 → 640 px (`config/default.yaml`). Report, slides, demo script and local check re-generated from new results.

## [v1.0-university] — 2026-10-27

University Edition complete: dataset pipeline, OpenCV laboratory, HOG+SVM baseline, YOLO11n detector (test mAP@50 0.502), Streamlit app with SQLite inspections and reports, ≈200 tests, report (27 pages), slides (17), rehearsed demo. Verified against the completion checklist (`docs/completion_checklist.md`).

### Added — 2026-10-27
- Demo image selection script; final demo script with rehearsal record; completion checklist.

## [Unreleased]

### Added — 2026-10-27
- Trained YOLO11n detector (20 epochs), test evaluation results, deployed model `best-9d223a2c6364`.
- Detector results in docs/methodology_deep_learning.md §7; KI-018 (India performance), KI-019 (pothole recall).

### Added — 2026-10-25 (evaluation tooling, documentation)
- `scripts/evaluate_detector.py`, `scripts/deploy_detector.py`, `scripts/benchmark_inference.py`, `src/evaluation/matching.py`.
- Docs: deep-learning methodology, architecture, installation/testing guide, report outline, slide outline, demo script.

### Fixed — 2026-10-25
- Documented India excluded-box count corrected from 2,233 to 1,372 (arithmetic error; data and code were unaffected).
- Detector warm-up on load (first analysis no longer includes ~14 s start-up).

### Added — 2026-10-25 (Phases 5–6)
- YOLO training wrapper with `--resume`; GPU/CPU timing trials (docs/phase5_training_timing.md).
- Streamlit app (`app.py`, `app_pages/`): overview, analysis, saved inspections, reports, processing lab, evaluation, model & limitations.
- Inference module, SQLite inspection repository (schema v1), inspection service, HTML/CSV reports, shared limitations text.
- `ROAD_AI_CONFIG` environment variable for alternative configuration (used by tests).

### Added — 2026-10-23 (Phases 2–3)
- RDD2022 range-request downloader (parallel, resumable, CRC-verified); remote XML class scanner.
- VOC parser and YOLO converter; preparation pipeline with manifest, summary and leakage report.
- India subset prepared as `rdd_india_v2`; `docs/dataset.md`.
- OpenCV image-processing lab (`src/processing/operations.py`, `pipeline.py`, `scripts/processing_demo.py`); `docs/methodology_image_processing.md`.
- Annotation inspection and label visualisation scripts.

### Added — 2026-10-23 (combined dataset, Phase 4)
- `rdd_combined_v1` (India + China_MotorBike + United_States).
- HOG + LinearSVC patch baseline (`src/ml/`), training/evaluation and per-country scripts; `docs/methodology_classical_ml.md` with measured results.

### Fixed
- `.gitignore` rule `data/` also ignored `src/data/`, so the data-pipeline code was missing from commits until `bff5157`. Rules are now anchored (`/data/`). Verified with a fresh clone that passes all tests.

### Changed
- Near-duplicate grouping moved from 64-bit dHash (≤ 6) to 256-bit dHash (≤ 50); large groups forced to train (D-010).

### Added — 2026-10-23 (Phase 1)
- Git repository, `.gitattributes`, project-local `.venv` (Python 3.13.6).
- `requirements.txt` (direct deps) and `requirements-lock.txt` (full freeze); PyTorch cu126.
- `config/default.yaml` and `src/config.py` (validated config, path resolution).
- `src/detection/device.py` — GPU self-test with automatic CPU fallback.
- `src/processing/image_io.py` — content-based image validation and size limits.
- `scripts/check_environment.py`, `scripts/benchmark_training_step.py`.
- Unit tests (27) and real-device smoke tests (4); `pyproject.toml` pytest config.
- `README.md` with installation instructions; `docs/phase1_gpu_benchmark.md`.

### Added — 2026-10-23
- Phase 0 environment audit (`docs/phase0_environment_audit.md`).
- Project-control documents: `PROJECT_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `CHANGELOG.md`.
- `.gitignore` excluding virtual environment, datasets, model weights and outputs.
