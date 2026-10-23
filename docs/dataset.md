# Dataset — Provenance, Preparation and Splits

**Status:** India subset downloaded, CRC-verified, inspected, converted and split (`data/processed/rdd_india_v2`). Verified 2026-10-23.

## 1. Source and licence

- **Dataset:** RDD2022, the multi-national Road Damage Dataset released through CRDDC'2022.
- **Authors:** Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Sekimoto, Y. (2022). arXiv:2209.08538.
- **DOI:** 10.6084/m9.figshare.21431547.v1
- **Licence:** CC BY 4.0. Attribution is required, and the citation above must appear in the report and README.
- **Pakistan is not among the source countries.** Results on this data are not validated performance on Pakistani roads.

## 2. Acquisition

The release is one 13.26 GB zip containing one *stored* (uncompressed) zip per country. Using HTTP range requests (`src/data/remote_zip.py`), only `RDD2022/India.zip` (526.7 MB) was downloaded and verified against the archive's CRC-32.

figshare throttled each connection to ~5–8 KB/s, so the downloader fetches 8 MB segments over 16 parallel connections, with resumption and retries. Measured aggregate speed: 0.04–0.24 MB/s.

```bash
.venv/Scripts/python.exe scripts/download_rdd2022.py India
```

Extracted to `data/raw/RDD2022/extracted/India/`:
- `train/`: 7,706 images and 7,706 Pascal VOC XMLs
- `test/`: 1,959 images with **no** annotations, so they are unused for evaluation

The original files are never modified.

## 3. Inspection of raw annotations (India)

Script: `scripts/inspect_annotations.py` → `outputs/dataset_inspection/India.json`

| Property | Value |
|---|---|
| Annotated images | 7,706 (all 720×720; XML sizes match the real image sizes) |
| Images with no box at all | 3,921 (51 %) |
| Boxes | 8,203 |
| Out-of-bounds / zero-size boxes | 0 / 0 |
| Parse errors | 0 |

Labels present (boxes):

| Label | Boxes | Used? |
|---|---|---|
| D40 pothole | 3,187 | yes |
| D20 alligator crack | 2,021 | yes |
| D00 longitudinal crack | 1,555 | yes |
| D44 | 1,062 | excluded |
| D01 | 179 | excluded |
| **D10 transverse crack** | **68** | yes |
| D43 | 57 | excluded |
| D11 | 45 | excluded |
| D50 | 28 | excluded |
| D0w0 | 1 | excluded (apparent typo; **not** relabelled) |

**Class decision (D-009):** the official RDD2022 label map (`label_map.pbtxt`) defines only D00, D10, D20 and D40, so only these are kept. The other labels appear to come from earlier RDD releases (in RDD2020 terminology they include construction joints, blurred markings and manholes). We have not verified their exact definitions for this release, so we do not use them. Excluded boxes are counted (2,233), not silently dropped. An image whose boxes are all excluded becomes a background image.

Damage is small relative to the frame. Median box area as a fraction of the image: D40 0.9 %, D00 1.7 %, D10 1.8 %, D20 9.6 %.

## 4. Conversion

`src/data/voc.py`: VOC (xmin, ymin, xmax, ymax in pixels) → YOLO (class cx cy w h, normalised).
- Boxes are clipped to the image (0 needed on India).
- Boxes smaller than 1 px after clipping are dropped (0 on India).

The real image size is read from the JPEG, not trusted from the XML.

## 5. Splits and leakage control

The images were captured while driving, and the same places were photographed repeatedly. File numbering is shuffled, so sequence order cannot identify repeat visits.

**Method:**
1. Compute a 256-bit difference hash (dHash, 16×16) per image.
2. Link images whose hashes differ by ≤ 50 bits, transitively (union-find), into groups.
3. Assign whole groups to train/val/test (70/15/15), ordered by a seeded hash (seed 42). Multi-image groups larger than 2 % of the data always go to train.

**Why these settings (evidence in `outputs/dataset_inspection/`):**
- With 64-bit hashes at ≤ 6 bits, chaining merged 1,495 images into one group. Inside it, the median pairwise distance was 19 of 64 bits, so most members were unrelated. This left val with only 55 images.
- Visual inspection showed pairs at 48–50 of 256 bits were still the *same place at a different moment* (e.g. India_000000/India_003101, India_000035/India_002865). Hence the threshold of 50.

**Result (`rdd_india_v2`):**

| Split | Images | Background images | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| train | 5,395 | 3,125 | 1,067 | 47 | 1,472 | 2,227 |
| val | 1,156 | 683 | 247 | 14 | 276 | 477 |
| test | 1,155 | 675 | 241 | **7** | 273 | 483 |

Groups: 5,586. Images in multi-image groups: 2,469. Largest group: 1,156 (placed in train).

**Residual similarity:** this is measured, not assumed away. For each val/test image, we measured the distance to its most similar training image:

| Split | ≤ 50 bits | ≤ 60 bits | ≤ 70 bits | Median |
|---|---|---|---|---|
| val | 0 % | 36 % | 73 % | 64 |
| test | 0 % | 41 % | 74 % | 63 |

Because same-place pairs were observed near 50 bits, some val/test images very likely show road sections that also appear in training. **India test metrics may therefore be optimistic.** A cross-country evaluation (training on India, testing on another country) would give a leakage-free estimate of generalisation.

## 6. Known data limitations

1. **D10 is severely under-represented**: 68 boxes in total and 7 in test. D10 metrics on this split are statistically meaningless. Options are discussed in KNOWN_ISSUES (KI-012).
2. **Severe imbalance:** D40 has 47× more boxes than D10.
3. Annotations are coarse rectangles, and some are loose (see `outputs/label_checks/`).
4. No Pakistani images. India is a regional neighbour, but this is not validation for Pakistan.
5. Labels are visual damage categories, not engineering severity ratings.

## 7. Reproduce

```bash
.venv/Scripts/python.exe scripts/download_rdd2022.py India
.venv/Scripts/python.exe scripts/inspect_annotations.py India
.venv/Scripts/python.exe scripts/prepare_dataset.py --countries India --name rdd_india_v2
.venv/Scripts/python.exe scripts/visualize_labels.py --name rdd_india_v2 --n 12 --seed 3
```

`data/processed/rdd_india_v1` is the superseded first attempt (64-bit hash, unbalanced split). It is kept only for reference. Do not train on it.
