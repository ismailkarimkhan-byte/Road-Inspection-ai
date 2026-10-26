# University Edition — Completion Checklist

Criteria from the project guide (§20). Checked on **2026-10-27** against evidence in the repository. Labels: **Verified** = checked by running it; **Done (external)** = outside the code's control.

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | The documented environment can be created | **Verified** | A fresh `git clone` plus a new Python 3.13 venv from `requirements.txt` exactly as in the README: install succeeded, `pip check` clean, unit tests pass (see "Fresh environment check" below) |
| 2 | The application processes real sample images | **Verified** | Browser checks with RDD2022 test images and the user's photo (docs/demo_script.md rehearsal record; PROGRESS 2026-10-27) |
| 3 | Image-processing operations work | **Verified** | 51 unit tests (`tests/test_operations.py`); real-photo outputs in `docs/methodology_image_processing.md` |
| 4 | Classical ML baseline runs with genuine evaluation results | **Verified** | `models/hog_svm/rdd_combined_v1_20261023_2025/metrics.json` (test macro-F1 0.555), per-country results, confusion matrix |
| 5 | Detector has verified saved weights and working inference | **Verified** | `models/detector/best.pt` (`best-9d223a2c6364`, `deployed.json`); smoke test `tests/smoke/test_end_to_end.py` uses the real model; app rehearsal |
| 6 | Evaluation metrics come from real experiments | **Verified** | `test_evaluation.json` (`reportable: true`, 2,172 test images); report and slides read numbers from files at build time |
| 7 | The application works end to end | **Verified** | Rehearsal: upload → detect → threshold → save → saved list → report preview (temporary DB) |
| 8 | Core tests pass | **Verified** | `pytest`: 193 passed; `pytest -m smoke`: 7 passed (2026-10-27) |
| 9 | Inspection results can be saved | **Verified** | Rehearsal "Saved as inspection #1"; `tests/test_repository.py`, `tests/test_inspection_and_reports.py` |
| 10 | Reports can be generated | **Verified** | Report preview in the rehearsal; HTML/CSV tests |
| 11 | Installation and usage instructions are complete | **Verified** | `README.md`, `docs/installation_and_testing.md` (install, reproduce, run, test, troubleshooting); followed literally in the fresh-environment check |
| 12 | Academic report and presentation match the implementation | **Verified** | Both are generated from result files (`scripts/build_report.py`, `docs/presentation/build/build_slides.js`); rendered and checked page by page |
| 13 | Limitations and licensing documented | **Verified** | Report ch. 11, `docs/dataset.md` §1/§7, README, in-app "Model & limitations" page, every inspection report |
| 14 | Demonstration workflow tested | **Verified** | `docs/demo_script.md` rehearsal record |
| 15 | Recoverable backup or version-control checkpoint | **Verified (local only)** | Git history with tags `v0.1-scaffold` … `v0.4-detector`, `v1.0-university`. **No off-machine backup exists**: see "Open items" |

## Fresh environment check (2026-10-27)

Procedure: `git clone` of the repository into a temporary folder → `py -3.13 -m venv .venv` → `pip install -r requirements.txt` → `pip check` → import check → `pytest`.

| Check | Result |
|---|---|
| Install from `requirements.txt` | Exit code 0, 11.1 min (pip cache reused; a first-time install also downloads ~3 GB) |
| `pip check` | No broken requirements |
| Imports | torch 2.14.1+cu126 (CUDA available), ultralytics 8.4.184, OpenCV 5.0.0, Streamlit 1.66.1 |
| Unit tests in the fresh clone | **193 passed** |

The clone has no dataset or trained model (they are not in git, by design). The smoke tests and the app's detector therefore need the data and model steps in `docs/installation_and_testing.md` §3, or a copy of `models/detector/`. The temporary clone was deleted after the check.

## Open items (not blockers for tagging, but required before submission)

1. **Instructor approval of the working title.** The report cover and presentation still say the title awaits approval.
2. **Student review** of the report and slides; the report file is still named `_DRAFT`.
3. **Off-machine backup.** Everything (code, data, trained model) is on one laptop HDD. Recommended: copy the repository and `models/detector/` to a USB drive or private cloud storage, or push the repository to a private GitHub repository. This is the student's decision and account.
4. **Optional:** a small, properly sourced Pakistani road photo set for a qualitative local check.

## Not part of the University Edition

The Portfolio Edition (road sections, inspection history, comparisons, engineer reviews, prioritisation) has its own checklist and has not been started.
