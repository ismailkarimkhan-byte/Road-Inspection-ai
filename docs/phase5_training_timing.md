# Phase 5 — Detector Training Timing Trials

**Date:** 2026-10-23 · **Status:** Measured. The full training run has not been started yet (awaiting decision).

Setup: YOLO11n (COCO-pretrained, `models/pretrained/yolo11n.pt`), dataset `rdd_combined_v1` (10,142 train / 2,174 val images), Ultralytics 8.4.184, torch 2.14.1+cu126.

## Trial A — GPU (MX230), 512 px, batch 8, AMP, 10 % of training images

- The AMP self-check passed. 493/499 tensors were transferred from the pretrained weights (the 6 others are the 80→4-class head).
- **Measured: ~7 s per batch of 8 (≈ 0.87 s per image).** Stopped after ~10 batches because the rate was clear.
- `nvidia-smi` during training: utilisation 99–100 %, **SM clock 139 MHz**, clock-event reason **SW Thermal Slowdown: Active**, temperature 75–76 °C.
- `nvidia-smi -q`: **GPU Target Temperature 75 °C**, slowdown 96 °C, shutdown 101 °C.

**Cause:** the GPU already idles at ~73–75 °C (Phase 0/1). Under load, the driver's software thermal control holds it at its 75 °C target by cutting the clock to ~139 MHz, roughly a tenth of normal boost. The disk is not the bottleneck, because the GPU is 100 % busy. This is a laptop cooling limitation; the driver limit is a system safety setting and is **not** changed by this project.

Phase 1's random-input benchmark (0.18 s per image at 512/b8/AMP) did not reveal this, because its short bursts started from a cooler state.

## Trial B — CPU (i5-1035G1), 512 px, batch 8, 3 % of training images, 1 epoch

| Item | Measured |
|---|---|
| Training | 2.4–2.8 s per batch of 8 (≈ 0.33 s per image), **≈ 2.5× faster than the throttled GPU** |
| Validation, 2,174 images | 6 min 12 s |
| Inference (val) | 59 ms per image + 101 ms NMS post-processing (an untrained model emits many candidate boxes) |
| Wall time, 1 epoch incl. start-up and final validation | 1,028 s |

The mAP after this single warm-up epoch on 3 % of the data is ≈ 0. This is expected, and it is **not a performance result**.

## Projection for full CPU training (estimate, not a measurement)

1 epoch ≈ 1,268 batches × ~2.6 s ≈ 55 min training + ~6 min validation ≈ **61 min**.

| Epochs | Estimated time |
|---|---|
| 20 | ~20–21 h |
| 30 | ~30–31 h |

Sustained 100 % CPU load on this laptop may cause CPU throttling too, so real times could be longer. Early stopping (patience) may end the run sooner if validation fitness stops improving.

## Inference timing (2026-10-25, `scripts/benchmark_inference.py`, trial weights, 10 test images, 512 px)

Measured while CPU training was running in parallel:

| Device | First call | Warm median (min–max) |
|---|---|---|
| CPU | 10,093 ms | 286 ms (143–381) |
| GPU MX230 (throttled) | 1,462 ms | 142 ms (139–205) |

For single-image inference the GPU is ~2× faster than the busy CPU, despite throttling. Training is the opposite case: sustained load keeps the GPU pinned at 139 MHz. The app therefore keeps `device: auto` for inference. It warms the model up once when loading (`YoloDetector.warmup`), so the first analysed image does not report start-up cost. (A user's first analysis before this fix showed 14,255 ms.)

These timings must be re-measured with the final model and with training stopped before they are quoted in the report.

## Robustness

`scripts/train_detector.py --resume <run folder>` continues from `weights/last.pt` after any interruption. This was verified by a smoke test that crashes a real run after epoch 1 and resumes it to completion.

## Other observations

- Ultralytics warns of slow image reads from G: (2–3 MB/s). G: is on a 5,400 rpm HDD (HGST HTS545050A7E680); C: is an NVMe SSD with only ~20 GB free.
- `fraction` selects the first N % of files alphabetically, so trial subsets are dominated by China_MotorBike. Fine for timing, not for accuracy.
- The AMP check downloads `yolo26n.pt` once for its self-test (not used for training). No stray weight files were left in the project.
