# Methodology — Digital Image Processing Laboratory

**Status:** Implemented and unit-tested (51 tests). Checked visually on one synthetic image and two real RDD2022 India photos.

## Purpose

The laboratory demonstrates classical image-processing operations on road photographs, so their effects can be seen and explained. It is **separate from the deep-learning detector**: the detector receives the original image. We make no claim that any operation here improves detection unless a controlled experiment measures it (see "Possible experiment" below).

## Code

| File | Responsibility |
|---|---|
| `src/processing/image_io.py` | Safe loading: decodes bytes, checks content (not extension), size limits |
| `src/processing/operations.py` | 12 operations, each registered with parameters, valid ranges and a plain-language explanation |
| `src/processing/pipeline.py` | Runs a chosen sequence, keeps every intermediate image, builds side-by-side comparisons |
| `scripts/processing_demo.py` | Applies preset pipelines to a photo and saves comparison sheets |

Each operation is listed once in a registry (`OPERATIONS`) that holds its title, explanation and parameter limits. The Streamlit page (Phase 6) will build its sliders and help text from that registry, so the UI and the code cannot drift apart. Every operation:
- accepts colour or grayscale `uint8` images;
- never modifies its input;
- validates parameters before processing, so a bad slider value gives a clear error instead of an OpenCV crash.

## Operations

| Operation | What it does | Why it matters for road images |
|---|---|---|
| Grayscale | Keeps brightness, drops colour | Damage is mostly a brightness difference |
| CLAHE | Local, clip-limited histogram equalisation (on the L channel of LAB for colour images) | Reveals faint cracks in shadow or glare; **also amplifies surface grain** (observed) |
| Gaussian blur | Weighted neighbourhood average | Suppresses grain before edge detection; too large a kernel erases thin cracks |
| Median blur | Neighbourhood median | Removes speckle/gravel texture while keeping edges sharper |
| Bilateral filter | Smooths only similar-brightness neighbours | Edge-preserving denoising |
| Canny | Gradient-based edges with hysteresis thresholds | Crack borders become thin lines |
| Thresholding (fixed / Otsu / adaptive) | Black-and-white segmentation; inverted so dark damage is white | Isolates dark cracks and potholes |
| Erosion / Dilation | Shrink / grow white regions | Remove specks / reconnect broken crack fragments |
| Opening / Closing | Erode→dilate / dilate→erode | Remove noise / fill gaps while roughly keeping size |
| Region of interest | Crop by fractions of width/height | Exclude sky, vehicles and roadside |

## Presets in the demo

1. **crack_edges:** grayscale → CLAHE → Gaussian blur → Canny
2. **dark_regions:** grayscale → median blur → adaptive threshold → opening → closing
3. **roi_edges:** crop the lower 60 % → crack_edges → dilation

## Observations so far (synthetic image only)

- **Adaptive threshold window size matters.** With a 51 px window, an ~80 px pothole came out as a hollow ring: its interior is dark, but so is its local neighbourhood, so it is not "darker than average". With 101 px or 151 px windows (and with Otsu), the pothole was filled. This is an inherent property of local thresholding, not a code defect. The window must be larger than the damage being segmented.
- **CLAHE increases visible grain**, which is why blurring follows it in the edge preset.
- Canny produced edges along the crack and pothole outline and none on plain asphalt or sky.

## Observations on real RDD2022 India photos (2026-10-23)

Outputs: `outputs/processing/India_006668_*.jpg`, `outputs/processing/India_008468_*.jpg`.

- **CLAHE visibly improves human visibility of a longitudinal crack** (India_006668).
- **Canny edges are dominated by the background** (buildings, cranes, vegetation, vehicles). The faint crack yields only short fragments at default thresholds (50/150). Restricting to the road ROI and lowering thresholds are necessary for crack-focused edge maps.
- **Adaptive thresholding does not isolate alligator cracking** in India_008468 (low contrast). It segments cloud edges, wall lettering and a vehicle instead.

**Conclusion for the report:** classical operations respond to *any* strong intensity change, not specifically to damage. They are useful for visualisation and feature engineering, but they cannot detect damage reliably in uncontrolled dashcam scenes. This is the motivation for learned models (HOG+SVM baseline, YOLO detector). These are qualitative observations on two images, not a quantitative evaluation.

## Limitations

- Classical thresholds and edges respond to *any* dark or high-contrast pattern: shadows, oil stains, lane markings, joints and patches will all appear as "damage". This is the main motivation for the learned approaches (HOG+SVM, YOLO).
- "White-pixel fraction" reported by the demo is a descriptive statistic of the processed image. It is **not** a damage measurement or severity score, and it depends on image scale and parameters.

## Possible experiment (only if time permits)

Train or evaluate the detector on CLAHE-preprocessed images versus original images, with an identical split and settings, and compare mAP. Until such an experiment is run, the report must not claim that preprocessing helps the detector.
