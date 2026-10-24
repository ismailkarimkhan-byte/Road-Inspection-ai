# Decisions Log

Each entry: date, decision, reason, status (Proposed / Approved / Superseded).

## D-011 — Primary dataset = India + China_MotorBike + United_States (2026-10-23, Approved by user)
India has only 68 D10 boxes. A remote XML scan ranked the candidates by D10 per GB. The user chose US + China_MotorBike (0.63 GB). Result: D10 = 4,459 boxes; 14,488 images total (`rdd_combined_v1`).

## D-012 — HOG+SVM C grid lowered to {1e-4 … 1e-2} (2026-10-23, Implemented)
On India, the best C (0.001) was the smallest value tried, and C=1 took 16 min while scoring worst. The script now warns if the best C lies at the edge of the grid.

## D-009 — Keep only D00/D10/D20/D40; exclude other labels with counts (2026-10-23, Implemented)
India XMLs contain 10 labels. Only the four in the official `label_map.pbtxt` are used. 1,372 excluded India boxes (D44 1,062, D01 179, D43 57, D11 45, D50 28, `D0w0` 1) are counted in `summary.json`; with China_MotorBike's 277 `Repair` boxes the combined total is 1,649. (Corrected 2026-10-25: an earlier figure of 2,233 was an arithmetic error.) `D0w0` is not relabelled to D00, because that would be a guess.

## D-010 — 256-bit dHash, threshold 50, groups kept within one split (2026-10-23, Implemented)
64-bit hashes chained unrelated images into a 1,495-image group. Visual checks showed same-place pairs up to ~50/256 bits. Large groups (> 2 %) go to train. Residual similarity is measured and reported, not assumed zero. Details: docs/dataset.md §5.

## D-007 — Train on the MX230 with AMP; start at imgsz 512, batch 8 (2026-10-23, Proposed)
Measured (docs/phase1_gpu_benchmark.md): GPU+AMP is ~2–3× faster than the CPU per training step; 512/8/AMP gave the best throughput (0.18 s/image, 676 MB VRAM). To be re-measured with real data before the full run.

## D-008 — Ultralytics analytics disabled (2026-10-23, Implemented)
Set `sync=False` in Ultralytics' user settings file for privacy. This file is user-level (`%APPDATA%\Ultralytics`), created by the install itself.

## D-001 — Use Python 3.13.6 in a project-local `.venv` (2026-10-23, Approved)
All required packages publish Python 3.13 Windows wheels (verified on PyPI and download.pytorch.org). No need for Python 3.12. The bare `python` command is a broken Store alias, so commands use `py -3.13` or `.venv\Scripts\python.exe`. Python 3.14 (the `py` default) is not used.

## D-002 — Do not use or modify `G:\Python\.venv` or `G:\Python\Jarvis` (2026-10-23, Approved by project guide)

## D-003 — PyTorch from the `cu126` index, verified on the MX230 before relying on it (2026-10-23, Approved — verified working)
The MX230 is Pascal (sm_61). Newer CUDA builds have dropped older architectures; `cu126` is the most likely build to still support it. Verification: `torch.cuda.get_arch_list()` and a real GPU tensor operation. Fallback order: older `cu126` torch → CPU.

## D-004 — Dataset: RDD2022, range-extracted by country, India first (2026-10-23, Proposed)
The release is one 13.26 GB zip, but the server supports HTTP range requests, so we can download only the files we need. India (7,706 labelled images) is the most comparable to Pakistani roads. Licence CC BY 4.0. Official test folders have no labels, so our test set is carved from labelled `train`.

## D-005 — Detector: Ultralytics YOLO (nano), AGPL-3.0 licence noted (2026-10-23, Proposed)
Best fit for a 2 GB GPU and a 4-week timeline. AGPL-3.0 is fine for an academic project and a public open-source portfolio repo; a **closed-source commercial** product would need an Ultralytics enterprise licence or a switch to a permissive detector (e.g. torchvision Faster R-CNN / SSDlite, BSD). Documented in README.

## D-006 — Classical baseline: HOG + linear SVM on image patches (2026-10-23, Proposed)
Patches sampled from VOC boxes (positives, ≥ overlap threshold) and from background regions with no overlap (negatives); ambiguous partial-overlap patches are discarded. Splits done at the source-image level to prevent leakage. Rules finalised in Phase 4 after inspecting real box sizes.
