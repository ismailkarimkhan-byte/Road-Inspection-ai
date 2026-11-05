# Methodology — Deep-Learning Road-Damage Detector (YOLO11n)

**Status:** **Verified.** Stage 1 trained (20 epochs) and evaluated once on the test split (2026-10-27; §7). Stage 2 fine-tuned at 640 px, evaluated and deployed (2026-11-06; §6a).

## 1. Task

**Object detection.** For each road photograph, predict zero or more axis-aligned boxes, each with a class (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) and a confidence score. This differs from the HOG+SVM baseline, which only classifies pre-cut patches (docs/methodology_classical_ml.md §1).

## 2. Model and transfer learning

| Item | Choice | Reason |
|---|---|---|
| Architecture | Ultralytics **YOLO11n** (≈ 2.6 M parameters, 6.5 GFLOPs) | Smallest current YOLO; fits the hardware (§4) |
| Initialisation | COCO-pretrained weights (`models/pretrained/yolo11n.pt`, Ultralytics assets v8.4.0) | **Transfer learning**: low-level features (edges, textures) learned on 118 k COCO images are reused. Only the class-specific head (6 of 499 tensors) starts from scratch for our 4 classes. |
| Framework | PyTorch 2.14.1 + Ultralytics 8.4.184 | Maintained, reproducible training/evaluation API |
| Licence | AGPL-3.0 | Fine for academic/open-source use (DECISIONS D-005) |

YOLO is a one-stage detector: a convolutional backbone extracts features at several scales, a neck (feature pyramid) combines them, and a decoupled head predicts box coordinates and class scores at every location in one forward pass. Overlapping predictions are merged by non-maximum suppression (NMS).

## 3. Data

`rdd_combined_v1` (docs/dataset.md §7): India + China_MotorBike + United_States RDD2022 images.

| Split | Images | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| train | 10,142 (3,294 without damage) | 7,341 | 2,969 | 2,521 | 2,581 |
| val | 2,174 | 1,824 | 722 | 503 | 494 |
| test | 2,172 | 1,818 | 768 | 472 | 482 |

The splits are leakage-aware: near-duplicate (same-location) images are grouped with a 256-bit dHash and kept in one split. Residual similarity is measured and reported. Images with no damage are kept in training as negative examples.

## 4. Hardware and why training runs on the CPU

Measured (docs/phase5_training_timing.md):
- The MX230's driver target temperature is 75 °C, and the GPU idles at about 75 °C. Under sustained load, software thermal slowdown holds it at **139 MHz**, giving 0.87 s per training image.
- The i5-1035G1 CPU trains at **≈ 0.33 s per image**, so training runs on the CPU.
- Mixed precision (AMP) is not used, because it is GPU-only.

## 5. Training configuration (`models/detector/runs/combined_v1_yolo11n_512_cpu_e20/args.yaml` is authoritative)

| Setting | Value | Note |
|---|---|---|
| Image size | 512 px | 640 was not affordable on the CPU; small cracks lose some detail (limitation) |
| Batch | 8 | |
| Epochs | 20 | ≈ 80–90 min/epoch measured, ≈ 27–29 h in total |
| Optimiser | Ultralytics `auto` → **AdamW, lr 0.00125, momentum 0.9**, weight decay 0.0005 (on weights only) | As logged at start-up |
| Augmentation | Mosaic 1.0 (off for the last 10 epochs), HSV jitter (h 0.015, s 0.7, v 0.4), translate 0.1, scale 0.5, horizontal flip 0.5; mixup 0 | No vertical flip (`flipud` 0): road images have a fixed up/down orientation. Values from `args.yaml`. |
| Early stopping | patience 20 (effectively off for 20 epochs) | The best epoch is selected on **validation** mAP50–95 |
| Seed / determinism | 42 / deterministic = True | |
| Resume | `scripts/train_detector.py --resume <run>` | Verified by a crash-and-resume smoke test |

The application never trains. Training runs only through `scripts/train_detector.py`.

## 6. Evaluation protocol

1. **Model selection:** Ultralytics saves `best.pt` at the epoch with the best validation fitness. The **test split is not used** during training or selection.
2. **Test evaluation, run once:** `scripts/evaluate_detector.py --run <run> --dataset rdd_combined_v1` on all 2,172 test images:
   - **Precision, recall, mAP@50 and mAP@50–95**, overall and **per class**. COCO-style mAP uses `conf ≥ 0.001` with NMS IoU 0.7, as standard for mAP.
   - The same metrics **per country** (India, China_MotorBike, United_States), to expose domain differences.
   - Confusion matrix and precision–recall curves.
   - **Error analysis at the app's operating threshold** (confidence ≥ 0.25, NMS IoU 0.45): per-class TP/FP/FN, where a prediction counts as a match if IoU ≥ 0.5 with a same-class box. Also class confusions (correct location, wrong class), the 12 images with the most confident false alarms, and the 12 with the most missed damage.
   - **Speed**: preprocessing, inference and NMS time per image, with the device recorded.
3. **Inference speed for the app:** `scripts/benchmark_inference.py`, warm median over 10 images. It must be re-measured with training stopped.

**Interpretation rules:**
- Confidence scores are not calibrated probabilities.
- Validation metrics are optimistic for the chosen epoch; the reported number is the **test** result.
- Due to residual same-route similarity (docs/dataset.md §5), the India test result may be optimistic.
- Nothing here measures performance on Pakistani roads.

## 6a. Fine-tuning at 640 px and the deployed model (2026-11-05/06, D-014)

The sections below describe stage 1 at 512 px. A second stage (`models/detector/runs/finetune_640_e10`) fine-tuned its best weights for 10 epochs at 640 px (batch 8, CPU, AdamW lr 0.0003, warm-up 1 epoch, mosaic off for the last 5 epochs; ≈ 15 h, no interruptions). **This model is deployed as `best-ecdf1d968141`.** The stage 1 model is kept as a backup in `models/detector/` and in its run folder.

**Adoption rule, written before training finished:** adopt only if validation mAP50–95 rises by ≥ 0.005, using `map_eval`. Result (`docs/report/data/finetune_val.json`): 0.2544 → 0.2759, so adopted. `map_eval` scores both models lower than Ultralytics' validator (0.254 vs 0.263; 0.276 vs 0.289). The cause was not investigated; the outcome is the same with either.

**Test split (Ultralytics' validator, both models):**

| Measure | Stage 1 (512 px) | Final (640 px) |
|---|---|---|
| Precision / recall | 0.549 / 0.489 | 0.579 / 0.520 |
| mAP@50 / mAP@50–95 | 0.502 / 0.245 | **0.540 / 0.273** |
| China mAP@50 | 0.688 | 0.739 |
| United States mAP@50 | 0.427 | 0.465 |
| India mAP@50 | 0.269 | 0.279 |
| D40 recall at conf ≥ 0.25 | 0.243 | 0.278 |

- **India did not clearly improve:** mAP@50 moved 0.256 → 0.253 on validation and 0.269 → 0.279 on test, small changes in opposite directions.
- The test split had been used once before, for stage 1. It played no part in the adoption decision, but this evaluation is not as untouched as the first.
- Full results: `models/detector/runs/finetune_640_e10/test_evaluation.json`. Inference speed: `models/detector/inference_benchmark.json`.

## 7. Stage 1 results (test split, evaluated once on 2026-10-27; source `models/detector/runs/combined_v1_yolo11n_512_cpu_e20/test_evaluation.json`)

**Training:** 20/20 epochs, 25 Oct 01:22 → 23:06 (≈ 21 h of compute; one laptop sleep, no restarts). The best epoch, by validation mAP50–95, was **epoch 20** (val P 0.565, R 0.495, mAP50 0.518, mAP50–95 0.263). Validation mAP50 rose from 0.124 at epoch 1 to 0.518 at epoch 20 and was still rising slowly.

**Stage 1 model:** `best-9d223a2c6364` (SHA-256 9d223a2c6364…), deployed until 2026-11-06.

### 7.1 Overall and per class (2,172 test images, 3,540 boxes; NMS IoU 0.7, conf ≥ 0.001)

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---|---|---|
| D00 longitudinal | 0.571 | 0.609 | 0.603 | 0.333 |
| D10 transverse | 0.503 | 0.594 | 0.553 | 0.260 |
| D20 alligator | 0.580 | 0.492 | 0.527 | 0.258 |
| D40 pothole | 0.543 | 0.264 | 0.325 | 0.129 |
| **All** | **0.549** | **0.489** | **0.502** | **0.245** |

The test mAP50 (0.502) is close to the validation mAP50 at the selected epoch (0.518), so the epoch selection did not overfit the validation set noticeably.

### 7.2 Per country

| Country | Images | P | R | mAP@50 | mAP@50–95 | mAP@50: D00 / D10 / D20 / D40 |
|---|---|---|---|---|---|---|
| China_MotorBike | 308 | 0.686 | 0.646 | **0.688** | 0.386 | 0.697 / 0.647 / 0.691 / 0.715 |
| United_States | 807 | 0.447 | 0.399 | 0.427 | 0.215 | 0.634 / 0.530 / 0.532 / 0.011 (12 boxes) |
| India | 1,057 | 0.350 | 0.273 | **0.269** | 0.110 | 0.264 / 0.012 (7 boxes) / 0.483 / 0.316 |

India, the subset closest to Pakistani conditions, is the hardest. Classes with very few test boxes (India D10, US D40) are unreliable.

### 7.3 Error analysis at the app threshold (conf ≥ 0.25, match if IoU ≥ 0.5 and same class)

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1,019 | 517 | 799 | 0.663 | 0.561 | 0.608 |
| D10 | 441 | 314 | 327 | 0.584 | 0.574 | 0.579 |
| D20 | 232 | 130 | 240 | 0.641 | 0.492 | 0.556 |
| D40 | 117 | 63 | 365 | 0.650 | 0.243 | 0.354 |

- **Class confusions are rare** (53 in total; the most common is D20→D00 with 20). Most errors are **misses or extra boxes**, not wrong classes.
- **Potholes are most often missed** (365 of 482). In India alone, 343 of 444 D40 boxes were missed.
- **Qualitative review of the 24 gallery images** (`test_eval/errors/`):
  - Many of the most confident "false alarms" lie on visible cracks, but with a different box extent from the annotation, e.g. one long box where the annotator drew short pieces (China_MotorBike_000598, 001738), or overlapping the label with IoU < 0.5 (India_000917, 002321).
  - Some are true errors on road markings (crosswalk, China_MotorBike_001844).
  - Missed damage is dominated by small, distant potholes in Indian dashcam frames (India_007147, 004345, 009009), and by many small annotated boxes covered by one large prediction (India_008597).

  This is an observation on a small sample, not a measured rate.

### 7.4 Speed

Ultralytics validation on the GPU (MX230, thermally throttled): 2.9 ms preprocessing + **98 ms inference** + 4.8 ms NMS per image at 512 px. App benchmark with trial weights (§6 of docs/phase5_training_timing.md): warm median 142 ms GPU / 286 ms busy CPU. Re-measure with the final model before quoting in the report.

### 7.5 Informal check on a Pakistani-looking road photo (not evidence)

A user-supplied photo of unknown provenance (`outputs/informal_tests/rickshaw_road.jpg`; not committed) shows severe surface break-up with loose aggregate. The stage 1 model produced one D20 box at 0.31 over the broken lower area and missed the edge crack and the central broken patch; at threshold 0.5 it produced none. The final 640 px model produces no box at 0.25. This illustrates the domain-shift limitation. It is **not** a validation result.

## 8. Limitations

- A 640 px input and a nano-sized model trade accuracy for feasibility on the available hardware.
- Annotation noise (loose boxes, unannotated damage) affects both training and the test labels.
- Domain mix: three cameras and road types with different class mixes (KI-015).
- No validation on Pakistani roads; no physical size, severity or structural assessment (docs/README limitations).
