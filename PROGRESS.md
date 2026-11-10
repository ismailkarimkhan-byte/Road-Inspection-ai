# Progress

Status labels: Not started · In progress · Blocked · Implemented · Tested · Verified

## Current state (2026-11-06)

| Area | Status |
|---|---|
| Phase 0 — environment audit | **Verified** (`docs/phase0_environment_audit.md`) |
| Phase 1 — git, `.venv`, dependencies, GPU | **Verified** (`docs/phase1_gpu_benchmark.md`) |
| Phase 2 — India dataset | **Verified**: downloaded and CRC-checked, inspected, converted, split (`data/processed/rdd_india_v2`), labels checked visually (`docs/dataset.md`) |
| Phase 2 — D10 scarcity (KI-012) | **Resolved**: US + China_MotorBike added → `rdd_combined_v1` (14,488 images, D10 = 4,459) |
| Phase 4 — HOG + SVM baseline | **Verified**: trained and evaluated; test macro-F1 0.56 (5-way patch classification); per-country + error analysis in `docs/methodology_classical_ml.md` |
| Phase 3 — OpenCV image-processing lab | **Tested** (51 tests); checked on synthetic + 2 real photos (`docs/methodology_image_processing.md`); UI page in Phase 6 |
| Config, device selection, image I/O | Tested; device verified on real GPU |
| Phase 5 — YOLO detector | **Verified**: 20 epochs at 512 px (test mAP50 0.502), then 10 fine-tuning epochs at 640 px (test mAP50 0.540, mAP50–95 0.273; India 0.279), deployed as `best-ecdf1d968141`; app checked end to end in the browser with the real model |
| Detector evaluation / deployment scripts | Tested (unit + pipeline check on trial weights); awaiting the real model |
| Docs: DL methodology, architecture, install/testing, report and slide outlines, demo script | Implemented (drafts; results sections pending) |
| Academic report (.docx) | **Complete draft** (30 pages, all sections, built from result files). Awaiting student review and instructor title approval. |
| References | **Verified** (14) |
| Slides (.pptx) | **Implemented** (20 slides incl. 1 backup; native charts from result files; validated; rendered and checked). Awaiting student review and rehearsal. |
| Phase 6 — Streamlit app, SQLite, reports | **Tested**: 7 pages render headlessly (AppTest, temp DB); inference/DB/service/report modules unit-tested; real-model end-to-end smoke test passes (trial weights); app checked in the browser. **Not yet verified with the real trained detector**, and upload flow not exercised in a browser (tool limitation). |

Tests: `pytest` → 212 passed; `pytest -m smoke` → 7 passed.

## Log

### 2026-11-10 — Subject presentations (DIP, ML, DL)
- Three new decks in `docs/presentation/subjects/` (Digital Image Processing 12 slides, Machine Learning 14, Deep Learning 15, with speaker notes) and a Word presenter's guide for each (slide images, what to say, likely questions with answers, key numbers, limits).
- Built from result files by `docs/presentation/build/build_subject_slides.js` and `scripts/build_subject_guides.py`; new figures by `scripts/make_subject_figures.py` (RDD2022 and synthetic images only; no local photos). Decks validated; every slide and guide page checked by eye. No existing file changed.
- Animations added (`scripts/animate_subject_decks.py`, 3 tests): fade transition on every slide; pictures, charts, tables, numbers and overview steps fade in automatically; cards fade in and bullets wipe in one per click (DIP 17 automatic + 32 click steps, ML 23 + 34, DL 23 + 41). Read back through PowerPoint and played in a slideshow; also seen playing in WPS Office, which the student uses.
- Rebuild order: slide script (same `NODE_PATH`/`PPTX_SKILL_DIR` as the main deck) → `scripts/animate_subject_decks.py` → `scripts/build_subject_guides.py` (needs PowerPoint to export slide images).

### 2026-11-10 — New local photos received; labelling tool; test protocol (D-018)
- 26 original photos (17 `cracked/`, 9 `sound/`), all sharp, daylight, 3072 × 4080; taken within 15 minutes, so several share a location. No `roads.txt`; location groups proposed from the photos, awaiting the student's confirmation.
- `scripts/label_photos.py` (Tk desktop tool, no model suggestions) with `src/data/local_labels.py`; 4 tests incl. real mouse events. `docs/labelling_guide.md`.
- Test protocol and adoption rule recorded before any label or model result (D-018). The model has not been run on the new photos.
- Student: all 26 photos are from One Unit, Bahawalpur, so they become a **test-only set** (D-019); no split is needed.
- Deployed model run once on all 26 (`scripts/one_unit_check.py`, `docs/report/data/one_unit_check.json`), scored against the student's folders (chosen before the model saw the photos): **cracked photos flagged 16/17, sound photos with a box 1/9** at conf 0.25. Boxes checked by eye: mostly on real damage. Caveats: the two 103411 "cracked" photos show little clear damage (boxes uncertain); 104149 false alarm on a dark patch; 104300 broken surface/pothole labelled D20, not D40; 104250 lane with potholes missed. Photo-level only.
- **Next action:** add to report and slides; box labels (`scripts/label_photos.py`) are optional, for box-level scores.

### 2026-11-06 — Resizing bug found and fixed (D-017)
- WhatsApp copies of the student's photos did better than the originals, which exposed a resizing bug. `shrink_large_image` in `src/detection/inference.py` now area-averages photos over 2× the input size. Largest dataset image is 720 px, so dataset results cannot change.
- Checked by uploading the 3 originals in the running app: cracked road 2 boxes at 0.25 (D20 0.39, 0.25); sound roads 0. These photos revealed the bug, so they are not independent evidence.
- **Next action:** wait for the new photos (`docs/local_photo_guide.md`); use them first to measure the current model, then decide whether fine-tuning on local photos is needed.

### 2026-11-06 — Local photo collection planned (D-016)
- Exploratory full-resolution tiles on the 3 local photos raised scores on the cracked road, but also put boxes on plain asphalt on all 3, so they were not added to the app. The test script was temporary.
- Student agreed to take 20–30 photos: guide in `docs/local_photo_guide.md`, folders `data/local_pakistan/new_photos/{cracked,sound}/` (not committed). **Next action: wait for the photos, check them, choose test roads before labelling, set up the labelling tool, write the adoption rule.**

### 2026-11-06 — 1280 px option tested and rejected (D-015)
- The student's upload of the 3 local photos gave "no damage"; reproduced with the app's code at conf 0.25 (not a bug). Two roads have no clear cracks; the cracked road is a real miss.
- Rule fixed first. Validation, deployed model: 640 px mAP50 0.557, mAP50–95 0.276; 1280 px 0.305, 0.115. Condition 1 failed (allowed drop 0.10), condition 2 passed (6.7 % → 4.9 %). **Setting not added**; the app is unchanged. Results: `docs/report/data/high_detail_val.json`.

### 2026-11-05 — Fine-tuning finished; validation comparison (D-014)
- Run `finetune_640_e10`: 10 epochs, 640 px, CPU, about 15 h, no interruptions. Ultralytics validation of best.pt: mAP50 0.566, mAP50–95 0.289.
- `scripts/compare_models.py` (validation only, `map_eval`): current 0.5131 / 0.2544 at 512 px; candidate 0.5566 / 0.2759 at 640 px. Gain 0.0215 meets the rule. Results: `docs/report/data/finetune_val.json`.
- Per country mAP50, current → candidate: China 0.672 → 0.775, US 0.439 → 0.476, **India 0.256 → 0.253 (no improvement)**.
- 2026-11-06 test evaluation, once (`--imgsz 640`): P 0.579, R 0.520, **mAP50 0.540, mAP50–95 0.273**; China 0.739, US 0.465, India 0.279; D40 recall at 0.25: 0.278. Deployed as `best-ecdf1d968141`; old model backed up (`models/detector/best_20261106_030209.pt`, also in its run folder and in git history). `config/default.yaml` imgsz → 640.
- Inference benchmark on mains: warm median 50 ms GPU, 107 ms CPU (battery run gave 101 / 284 ms and was discarded; the script now warns and records `on_mains`).
- Local photos at 640 px: no false alarms on the two sound roads; **cracked road still missed at 0.25** (D20 0.19 on the crack network at 0.10). Informal rickshaw photo: no box at 0.25 (was D20 0.31).
- Browser check found the evaluation page defaulting to the old run (sorted by folder time); fixed with a test. Sidebar runs now use their own training size.
- Demo images unchanged, scores updated; rehearsed through the pipeline with a temporary database, upload not clicked in the browser. Report rebuilt (30 pages), slides rebuilt (20). Tests: 212 unit + 7 smoke (smoke last run before the final small UI fix).

### 2026-11-04 — Inference-time enhancement experiment (D-013)
- New: `src/evaluation/map_eval.py` (mAP via Ultralytics' ap_per_class; 6 tests), `src/detection/enhance.py` (CLAHE preprocessing, tiled inference, per-class NMS merge; 10 tests), `scripts/enhancement_experiment.py`.
- Validation (2,174 images): baseline mAP50 0.513 / mAP50–95 0.254 (matches Ultralytics val closely); CLAHE 0.333/0.151; 640 px 0.492/0.230; tiled 0.425/0.177; CLAHE+tiled 0.298/0.111. None adopted under the pre-registered rule; test split untouched.
- Report §10.4 added (local check → §10.5, discussion → §10.6; future work updated); new slide (deck 19 slides).

### 2026-11-04 — Qualitative check on 3 local Bahawalpur photos
- Student's own photos (Pixel 7, 3 Nov 2026, 16:18–16:50 PKT) in `data/local_pakistan/photos/` (local only; GPS metadata not used). Records: `photo_records_filled.csv` (damage descriptions are Claude's visual observations, to be confirmed by the student; the student's template `photo_records.csv` was open in Excel and left untouched).
- Deployed model at 0.25: no false alarms on the two sound roads; **missed the clearly cracked road** (only D00 0.12 at 0.10). Exploratory larger input/cropping sometimes recovered cracks, inconsistently (`scripts/local_resolution_check.py`).
- Added `docs/local_check.md`, report §10.4 (Discussion → §10.5; abstract, limitations and discussion updated), and slide 13 (deck now 18 slides). No local photos are reproduced (people and a number plate visible).

### 2026-10-27 — University Edition v1.0
- Demo images chosen from the test split (`scripts/select_demo_images.py`): India_002714 (3/3 found), United_States_002326 (box-extent "mistake"), India_009875 (no damage). Demo script finalised and rehearsed end to end on a temporary database (real DB untouched).
- Full tests: 193 unit + 7 smoke passed (smoke tests now use the real deployed model).
- Fresh clone + fresh venv from `requirements.txt`: install OK (11.1 min with cache), `pip check` clean, 193 unit tests passed.
- Completion checklist (guide §20): all 15 items verified → `docs/completion_checklist.md`. Tagged `v1.0-university`.

### 2026-10-27 — Report completed; slides built
- Final-model inference benchmark (training stopped): GPU 23 ms, CPU 57 ms warm median per image (`models/detector/inference_benchmark.json`).
- Report: §10.3 results, §10.4 discussion, abstract (171 words), conclusion and future work; detector figures added. 27 pages, no pending markers; rendered and checked.
- Slides: `docs/presentation/Road_Inspection_Presentation.pptx` (17 slides) built by `docs/presentation/build/build_slides.js` from result files; native charts; speaker notes; skill validator passed; rendered via PowerPoint and checked (fixed a gallery overlapping the footer and one awkward phrase).
- The user's informal photo is mentioned in the report text only (unknown provenance); never copied into docs.

### 2026-10-27 — Detector trained, evaluated and deployed
- Training finished 25 Oct 23:06 (20/20 epochs; best = epoch 20, val mAP50 0.518). One laptop sleep (no loss), no restarts.
- Test evaluation (2,172 images, GPU): P 0.549, R 0.489, **mAP50 0.502, mAP50–95 0.245**. Per country mAP50: China 0.688, US 0.427, **India 0.269**. Weakest class: D40 (recall 0.24 at conf 0.25). Few class confusions; errors are mostly misses/extra boxes. Details in docs/methodology_deep_learning.md §7.
- Deployed via `scripts/deploy_detector.py` → `models/detector/best.pt` + `deployed.json`.
- App verified in the browser with the real model: evaluation page shows test results; upload of the user's rickshaw-road photo (informal, provenance unknown) → 1 × D20 at 0.31, edge crack missed. Nothing saved to the real DB.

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
University Edition is complete, with the fine-tuned detector deployed (docs/completion_checklist.md). Remaining items are the student's:
1. Instructor approval of the title (then remove "awaits approval" from the report and slides, and rename the report without `_DRAFT`).
2. Review the report and slides; rehearse the demo personally.
3. ~~Make an off-machine backup (KI-020).~~ Done 2026-10-29: private GitHub repository `ismailkarimkhan-byte/Road-Inspection-ai` (remote `origin`).
Portfolio Edition: not started; begin only on request.
