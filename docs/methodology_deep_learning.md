# Methodology — Deep-Learning Road-Damage Detector (YOLO11n)

**Status:** Training in progress (started 2026-10-25 01:22). The method below is final. **Results (§7) are filled only from `test_evaluation.json` after training.**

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

## 7. Results

*To be filled from `models/detector/runs/combined_v1_yolo11n_512_cpu_e20/test_evaluation.json` after training.*

## 8. Limitations

- 512 px input and a nano-sized model trade accuracy for feasibility on the available hardware.
- Annotation noise (loose boxes, unannotated damage) affects both training and the test labels.
- Domain mix: three cameras and road types with different class mixes (KI-015).
- No validation on Pakistani roads; no physical size, severity or structural assessment (docs/README limitations).
