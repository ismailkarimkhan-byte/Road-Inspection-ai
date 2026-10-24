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
| Detector evaluation / deployment scripts | Tested (unit + pipeline check on trial weights); awaiting the real model |
| Docs: DL methodology, architecture, install/testing, report and slide outlines, demo script | Implemented (drafts; results sections pending) |
| Academic report (.docx) | **Draft**: chapters 1–9, 10.1–10.2, 11 and references written; 10.3–10.4, abstract and conclusion pending detector results. Title still awaits instructor approval. |
| References | **Verified** (14) |
| Slides (.pptx) | Not started (outline only) |
| Phase 6 — Streamlit app, SQLite, reports | **Tested**: 7 pages render headlessly (AppTest, temp DB); inference/DB/service/report modules unit-tested; real-model end-to-end smoke test passes (trial weights); app checked in the browser. **Not yet verified with the real trained detector**, and upload flow not exercised in a browser (tool limitation). |

Tests: `pytest` → 110 passed; `pytest -m smoke` → 4 passed.

## Log

### 2026-10-25 — References verified; report draft (.docx)
- All references verified via Crossref, arXiv, JMLR, NeurIPS, Ultralytics docs and the original dHash post (`docs/report/references.md`). RDD2022 is now cited as *Geoscience Data Journal* (2024, doi 10.1002/gdj3.260).
- `scripts/make_report_figures.py`: figures from saved data (palette validated with the dataviz validator; value labels on all bars).
- `scripts/build_report.py` → `docs/report/Road_Inspection_Report_DRAFT.docx` (20 pages). All numbers are read from result files at build time; figure/table references auto-numbered; detector results, discussion, abstract and conclusion marked [PENDING]. Rendered via Word → PDF and checked page by page (fixed a blank page, an oversized figure, half-empty chapter pages).
- Docs-only tools: python-docx 1.2.0, PyMuPDF 2.0 (`requirements-docs.txt`).

### 2026-10-25 — Evaluation tooling and documentation (training running)
- `scripts/evaluate_detector.py` (test metrics overall/per country/per class, error analysis at the app threshold, galleries) and `scripts/deploy_detector.py` (requires full evaluation, backs up the previous model). Pipeline-checked on 30 images with trial weights, saved as `test_evaluation_partial.json` (marked non-reportable).
- `src/evaluation/matching.py` with tests; evaluation page shows test results.
- Docs: `methodology_deep_learning.md` (results pending), `architecture.md` (Mermaid diagrams), `installation_and_testing.md`, `report/academic_report_outline.md`, `presentation/slides_outline.md`, `demo_script.md`.
- **Correction:** the India excluded-box count was previously stated as 2,233; the correct figure is 1,372 (1,649 combined incl. 277 `Repair`). Fixed in dataset.md, DECISIONS.md and the outlines.
- Tests: 193 unit + 7 smoke.

### 2026-10-25 — Full detector training started; Phase 6 app
- Full CPU training started 01:22 (`models/detector/runs/combined_v1_yolo11n_512_cpu_e20`, 20 epochs, 512 px, batch 8). Observed 3.4–3.6 s/batch while other work ran, so ~75 min/epoch and ~25–27 h total estimated. Log: `outputs/logs/train_full.log`. Resume: `scripts/train_detector.py --resume <run folder>`.
- Streamlit 1.66.1 installed; `.streamlit/config.toml` disables usage statistics and binds to localhost.
- Built inference (`src/detection/inference.py`), SQLite repository (`src/database/`), inspection service, shared limitations text, HTML/CSV reports, UI helpers, 7 pages. `ROAD_AI_CONFIG` env var lets tests use temporary folders.
- Tests: 178 unit (incl. headless page tests) + 7 smoke (incl. real-model end-to-end).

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
1. Monitor training (`outputs/logs/train_full.log`); resume if interrupted.
2. When done: test-set evaluation script (mAP per class, per country, speed), error analysis, copy best.pt → `models/detector/best.pt` with a manifest, re-verify the app with the real model.
3. Then: academic report, slides, demo script (Phase 7).
