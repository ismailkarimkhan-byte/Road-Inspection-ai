# Decisions Log

Each entry: date, decision, reason, status (Proposed / Approved / Superseded).

## D-019 — All 26 One Unit photos become a test-only set (2026-11-10, Implemented; amends D-018 before any label or model result)
The student reports that all 26 photos were taken around One Unit, Bahawalpur. Splitting one area into training and test groups would leave the test roads next to, or the same as, the training roads, so items 1, 2 and 5 of D-018 are replaced:
- **All 26 photos are a test set only.** The deployed model has never seen them, and they were not used to find or fix anything.
- **They are never used for training or for choosing settings.** If local fine-tuning is tried later, it must use photos from other areas of Bahawalpur, and this set is evaluated once per candidate model.
- Items 3 (labels by the student, no model suggestions) and 4 (measurements) of D-018 stand.
- **Limitation, to be reported:** one area, one afternoon, one phone, so the score describes this area and these conditions only.

## D-018 — Local test protocol, fixed before any label or model result (2026-11-10, Partly superseded by D-019)
Data: 26 new photos taken by the student on 10 Nov 2026 (17 in `cracked/`, 9 in `sound/`; all 3072 × 4080 originals). The model has not been run on them, and they have not been labelled.
1. **Groups:** photos are grouped by location. The groups are confirmed by the student before the split is made. Near-duplicate shots always stay in one group.
2. **Split:** whole groups go to test, chosen at random with seed 20261110, until the test set has ≥ 40 % of the photos, including ≥ 4 photos with labelled damage and ≥ 3 without. The split is saved before labelling ends and before the model sees any test photo. The 3 photos from 3 November are training-only, because they were used to find the bug in D-017.
3. **Labels:** made by the student with `scripts/label_photos.py`, which shows no model suggestions. The folder name is ignored, and the labels decide whether a photo is damaged.
4. **Measurement:** the deployed model at conf 0.25, as in the app, reports on the test photos (a) photo-level detection, meaning the share of damaged photos with ≥ 1 box; (b) photo-level false alarms, meaning the share of undamaged photos with ≥ 1 box; (c) box recall and precision at IoU ≥ 0.5 with the same class, and class-agnostic at IoU ≥ 0.3; and (d) mAP@50. All are reported with raw counts. With so few photos they are rough, and they are not a basis for any claim beyond "measured on N local photos".
5. **Fine-tuning on the local training photos** (if it is done) is adopted only if, on the same test photos, photo-level detection improves, photo-level false alarms do not increase, and RDD validation mAP50–95 falls by no more than 0.01. The test photos are evaluated once per candidate model.

## D-017 — Area-average large photos before detection (2026-11-06, Implemented)
WhatsApp copies of the local photos were detected better than the originals. Cause: the library shrank 4,080-px photos to the input size in one bilinear step, which can erase thin cracks. `YoloDetector.predict` now area-averages any image with a side over 2× the input size down to the input size and maps the boxes back. No adoption rule was needed, because the largest dataset image is 720 px and is never changed, so validation and test results cannot change. Checked on the 3 local photos in the running app: cracked road D20 0.39 and 0.25 at conf 0.25; two sound roads none, even at 0.10. These photos revealed the bug, so they are **not independent evidence**. The new photos in D-016 are now used first to measure this; fine-tuning on them follows only if the score shows it is needed.

## D-016 — Collect local photos for tile-based fine-tuning and a local test set (2026-11-06, Approved by the user; photos pending)
Exploratory check on the 3 local photos with full-resolution tiles (640/960/1280 px, deployed model): scores on the cracked road rose (up to D20 0.72), but boxes also landed on plain asphalt on all 3 photos, so the method was not added to the app. Almost every box was D20, which suggests that close-up asphalt texture is being confused with cracking. Tile-based inference on dataset images had already been rejected (D-013). Plan: the student takes 20–30 photos from at least 8 roads (`docs/local_photo_guide.md`). Test roads are chosen before labelling and kept out of training. The 3 existing photos have already been inspected, so they are used for training only, never for testing. The student confirms all labels; none are invented. The adoption rule is to be written before any fine-tuning result is seen.

## D-015 — Optional high-detail mode (1280 px) for phone photos; rule fixed before results (2026-11-06, Rejected: not added)
Approved by the user after the deployed model missed the cracked Bahawalpur road at 640 px. On those 3 photos, 1280 px found the cracks at conf 0.25 with no false alarms, but 3 photos prove nothing. The dataset images are much smaller than phone photos, so validation can only show whether the mode does harm, not that it helps on phone photos.
**Rule (written before any 1280 px validation result was seen):** compare the deployed model at 1280 px with the same model at 640 px on the validation split with `map_eval`. Offer the mode as an opt-in setting only if both hold: (1) validation mAP50 falls by no more than 0.10; (2) among validation images with no annotated damage, the share with at least one box at conf ≥ 0.25 rises by no more than 5 percentage points. The default stays 640 px in any case. The test split and the local photos are not used for this decision. If either condition fails, the mode is not added and the attempt is reported.
**Result (`docs/report/data/high_detail_val.json`):** 640 px mAP50 0.5566, mAP50–95 0.2759; 1280 px mAP50 0.3049, mAP50–95 0.1147. Condition 1 failed (drop 0.25). Condition 2 passed (images without annotated damage that got a box: 6.7 % → 4.9 %). India mAP50 0.253 → 0.165. **Not added.** Dataset images are much smaller than phone photos, so this does not show how 1280 px behaves on phone photos, but the only evidence in its favour is 3 unannotated photos.

## D-014 — Fine-tune at 640 px; adoption rule fixed before results (2026-11-04, Implemented 2026-11-06)
Approved by the user after D-013 showed that inference-time changes do not help. Run `finetune_640_e10`: starts from `combined_v1_yolo11n_512_cpu_e20/weights/best.pt`, 640 px, batch 8, 10 epochs, CPU, AdamW lr0 0.0003, warmup 1 epoch, mosaic off for the last 5 epochs.
**Rule (written before training finished):** compare the new model at 640 px with the current model at 512 px on the validation split, using `src/evaluation/map_eval.py` (current model: mAP50 0.513, mAP50–95 0.254). Adopt only if validation mAP50–95 improves by ≥ 0.005. If adopted, evaluate once on the test split and deploy; report both models. If not adopted, keep the current model and report the attempt. The local photos are not used for this decision.
**Result (2026-11-05, `scripts/compare_models.py`, `docs/report/data/finetune_val.json`):** current model at 512 px mAP50 0.5131, mAP50–95 0.2544; candidate `ecdf1d968141` at 640 px mAP50 0.5566, mAP50–95 0.2759. Gain 0.0215, so the rule is met. **Caveat:** the gain comes from China_MotorBike and United_States; India, the closest available proxy for Pakistani roads, did not improve (mAP50 0.2557 → 0.2527, mAP50–95 0.1099 → 0.1046). Ultralytics' own validation of the same weights gave 0.566 / 0.289; that gap is not yet explained. **Outcome (2026-11-06, Implemented):** evaluated on test (mAP50 0.540, mAP50–95 0.273; India 0.279) and deployed as `best-ecdf1d968141`, on the user's go-ahead. The test split had been used once before, for the first model, but played no part in this decision.

## D-013 — Inference-time enhancements tested, none adopted (2026-11-04, Implemented)
After the local photos showed missed cracks, CLAHE preprocessing, tiled zoom-in, a 640-px input and CLAHE+tiled were compared with the current method on the validation split (`scripts/enhancement_experiment.py`). Rule fixed in advance: adopt only if val mAP50–95 improves by ≥ 0.005. All variants were worse (e.g. CLAHE mAP50 0.333 vs 0.513), so the current method is kept and the test split was not used. Conclusion: improvements require retraining (higher resolution and/or preprocessing during training), not inference-time changes. Results: `docs/report/data/enhancement_val.json`; report §10.4.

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
