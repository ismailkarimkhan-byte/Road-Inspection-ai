# Methodology — Classical Machine Learning Baseline (HOG + SVM)

**Status:** Implemented, unit-tested, trained and evaluated on real data (§6).

## 1. Task definition (and what this baseline is *not*)

The baseline is a **5-way patch classifier**: given a square image region, it predicts `background`, `D00`, `D10`, `D20` or `D40`.

It does **not** locate damage in a full photo. Its accuracy and F1 scores are classification metrics on pre-cut patches, which is an easier task than detection. They **must not be compared numerically** with the YOLO detector's precision, recall and mAP, which also depend on finding the right location.

## 2. From detection labels to patch labels

RDD2022 provides rectangles ("damage of class X is here"), not image-level labels. Patches are derived with fixed rules (`src/ml/patches.py`):

| Patch type | Rule |
|---|---|
| **Positive** | A square centred on each D00/D10/D20/D40 box. Side = longest box side × 1.1 (10 % context), minimum 16 px. Using a square avoids stretching thin cracks, so their orientation is preserved. Areas outside the image are reflect-padded. |
| **Background** | Random squares (side 8–25 % of image width) in the **lower half** of the image (road region) that overlap **no** annotated box of **any** label, including the six excluded labels. One per image (seed 42). |
| **Ambiguous** (discarded) | Any candidate background square that touches any box. It is never relabelled. |

Notes:
- Restricting background to the road region stops the classifier from learning the trivial "sky/trees vs road" difference.
- "Background" means *no annotated damage*, not *verified intact road*. Unannotated damage may exist (label noise).
- All patches from one image share that image's split (train/val/test) from the leakage-aware dataset split (docs/dataset.md). This prevents patch-level leakage.

## 3. Features

HOG (Histogram of Oriented Gradients; Dalal & Triggs, 2005) via scikit-image:
- Grayscale 64×64 patch, 9 orientation bins, 8×8-pixel cells, 2×2-cell blocks, L2-Hys normalisation
- Result: 1,764 features per patch

HOG describes the *directions of edges*. It suits cracks well: longitudinal (D00) vs transverse (D10) cracks differ mainly in edge orientation.

OpenCV 5 no longer ships `HOGDescriptor` in its main package, so scikit-image's reference implementation is used.

## 4. Classifier and model selection

- `StandardScaler` followed by `LinearSVC` (scikit-learn), `class_weight="balanced"` to counter class imbalance, `random_state=42`.
- C is chosen from {0.001, 0.01, 0.1, 1} by **macro-F1 on the validation split**. Macro-F1 weights every class equally, so rare classes (D10) count as much as common ones.
- The test split is used **once**, after C is fixed.

SVM decision values are margins, **not probabilities**, and are not calibrated.

## 5. Evaluation outputs (per run, in `models/hog_svm/<dataset>_<timestamp>/`)

- `metrics.json`: per-class precision, recall, F1 and support; accuracy; macro-F1; confusion matrix; C search; timing; environment; patch counts
- `confusion_matrix.png`: counts and row-normalised recall
- `misclassified_test_patches.jpg`: random sample of errors (true > predicted) for error analysis
- `model.joblib` + `config.json`: reusable model (`SavedClassifier.load`)

## 6. Results (measured 2026-10-23, CPU: Intel i5-1035G1)

### 6.1 Primary run: `rdd_combined_v1` (India + China_MotorBike + United_States)

Run folder: `models/hog_svm/rdd_combined_v1_20261023_2025/`

Patches (1 background per image):

| Split | background | D00 | D10 | D20 | D40 | Total |
|---|---|---|---|---|---|---|
| train | 10,049 | 7,341 | 2,969 | 2,521 | 2,581 | 25,461 |
| val | 2,155 | 1,824 | 722 | 503 | 494 | 5,698 |
| test | 2,159 | 1,818 | 768 | 472 | 482 | 5,699 |

C search (validation macro-F1): 0.0001 → 0.558, **0.0003 → 0.561**, 0.001 → 0.558, 0.003 → 0.554, 0.01 → 0.543. The curve is flat, so the model is insensitive to C in this range.

**Test results (C = 0.0003, evaluated once):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| background | 0.73 | 0.59 | 0.66 | 2,159 |
| D00 longitudinal | 0.66 | 0.70 | 0.68 | 1,818 |
| D10 transverse | 0.49 | 0.58 | 0.53 | 768 |
| D20 alligator | 0.40 | 0.40 | 0.40 | 472 |
| D40 pothole | 0.45 | 0.59 | 0.51 | 482 |
| **Macro average** | 0.55 | 0.57 | **0.56** | 5,699 |

Accuracy: 0.61. Confusion matrix: `confusion_matrix.png`.

### 6.2 Per-country test results (same model; `per_country.json`)

| Country | Patches | Accuracy | background | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|---|
| India | 1,983 | 0.65 | 0.77 | 0.48 | 0.04 (n=7) | 0.56 | 0.60 |
| China_MotorBike | 1,019 | 0.57 | 0.49 | 0.69 | 0.52 | 0.21 (n=69) | 0.15 (n=26) |
| United_States | 2,697 | 0.59 | 0.56 | 0.72 | 0.57 | 0.20 (n=152) | 0.10 (n=12) |

(Values are F1. Classes with small support are statistically unreliable.)

### 6.3 India-only reference run: `rdd_india_v2`

Run folder: `models/hog_svm/rdd_india_v2_20261023_1956/`. C grid {0.001, 0.01, 0.1, 1}; best 0.001 (edge of grid, which led to D-012).

Test: macro-F1 0.49, accuracy 0.67. Per class F1: background 0.78, D00 0.50, **D10 0.00 (7 patches)**, D20 0.57, D40 0.61.

### 6.4 Interpretation and error analysis

1. **Adding countries made D10 learnable** (F1 0.00 → 0.53) **without degrading India.** On India's test patches the combined model scores almost exactly like the India-only model (background 0.77 vs 0.78, D20 0.56 vs 0.57, D40 0.60 vs 0.61, D00 0.48 vs 0.50). The lower overall D20/D40 F1 is a test-composition effect: D20/D40 in US/China test data are rare and hard (F1 0.10–0.21).
2. **Lane markings are the main false-positive source.** Misclassified background patches include double yellow lines, white lane markings, a bike-lane symbol and a vehicle tyre, mostly predicted as D00. HOG encodes oriented edges, and painted lines are strong oriented edges.
3. **D20 is most confused with D00** (24 % of D20 patches). Alligator cracking contains crack lines, and its large boxes are downsampled to 64×64, which blurs the mesh pattern.
4. **Faint cracks are missed** (12 % of D00 predicted as background).
5. Background F1 is lower in US/China (0.49–0.56) than India (0.77). Every US/China image contains annotated damage, and their road regions contain many markings. We did *not* find clear evidence of unannotated cracks in the sampled errors, so we make no label-noise claim.

These are patch-classification metrics: they are **not comparable to detector mAP** (§1).

### 6.5 Timing

Measured on the CPU (`metrics.json`):

| Stage | Time |
|---|---|
| Patch extraction + HOG, 36,858 patches (incl. reading 14,488 images) | 170 s (≈ 4.6 ms per patch) |
| C search, 5 fits | 486 s (67–146 s per fit) |
| Final fit (C = 0.0003) | 69 s |
| SVM prediction, excluding HOG | 0.012 ms per patch |

## 7. Limitations

- Patch classification is easier than detection, because the patch is already centred on the damage.
- One background patch per image; the ratio of positive to background patches affects precision and recall trade-offs.
- Label noise: loose boxes and unannotated damage.
- HOG on 64×64 patches loses fine detail of very small or very large damage.
