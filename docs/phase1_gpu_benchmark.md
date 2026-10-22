# Phase 1 — GPU Verification and Training-Step Benchmark

**Date:** 2026-10-23 · **Status:** Verified (measured on this machine)

## GPU support

`scripts/check_environment.py` output (torch 2.14.1+cu126):

- `torch.cuda.is_available()` → True
- GPU: NVIDIA GeForce MX230, compute capability 6.1, 2.00 GB VRAM
- Compiled architectures: sm_50 sm_60 **sm_61** sm_70 sm_75 sm_80 sm_86 sm_90 → MX230 supported
- CUDA self-test, cuDNN Conv2d and fp16 autocast: all OK

## Raw compute (2048×2048 matmul ×5, fp32)

| Device | Time |
|---|---|
| CPU (i5-1035G1) | 0.92 s |
| MX230 | 1.17 s |

The GPU is not faster for plain fp32 matrix maths.

## YOLO11n training step (forward + backward + SGD, random input, 4 classes)

Script: `scripts/benchmark_training_step.py`. No data loading or augmentation, so real training will be slower.

| Device | AMP | imgsz | batch | s/step | s/image | Peak VRAM |
|---|---|---|---|---|---|---|
| CPU | – | 640 | 4 | 2.23 | 0.56 | – |
| MX230 | no | 640 | 4 | 1.93 | 0.48 | 901 MB |
| MX230 | yes | 640 | 4 | 1.03 (1.27 sustained, 30 steps) | 0.26–0.32 | 527 MB |
| CPU | – | 640 | 8 | 4.23 | 0.53 | – |
| MX230 | no | 640 | 8 | 6.88 | 0.86 | 1764 MB |
| MX230 | yes | 640 | 8 | 8.38 | 1.05 | 991 MB |
| MX230 | yes | 512 | 8 | 1.41 (15 steps) | **0.18** | 676 MB |

Observations:

- The GPU with AMP is ~2–3× faster than the CPU at small batch sizes.
- 640 px / batch 8 on the GPU was anomalously slow. `nvidia-smi` reported **SW thermal slowdown** (`0x20`) at ~75 °C during that run; VRAM pressure under Windows WDDM may also contribute. Not yet isolated.
- Best measured throughput: **512 px, batch 8, AMP**.

## Planning estimate (not a measurement)

At ~0.18 s/image compute plus data-loading overhead, one epoch over ~2,000 training images is roughly 8–12 minutes, so ~30 epochs is ~4–6 hours. To be re-measured with real data in Phase 5.
