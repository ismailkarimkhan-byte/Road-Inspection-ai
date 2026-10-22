# Phase 0 — Environment Audit

**Date:** 2026-10-23
**Performed by:** Claude Code (Opus 5.5), with direct terminal and filesystem access on the user's Windows machine.
**Status:** Verified (all findings below come from commands actually executed on this date).

## 1. Project directory

| Item | Finding |
|---|---|
| `G:\Python\Road Inspection AI\` | Exists. Was **empty** before Phase 0 (no files to protect inside it). |
| Git repository | No (not initialised yet). |
| Sibling folders in `G:\Python\` | `.venv`, `Jarvis`, `Vaultx`, `student_performance_system`, course folders, etc. |

**Protected — must never be modified by this project:** `G:\Python\Jarvis\`, the shared `G:\Python\.venv\`, and every other sibling folder in `G:\Python\`.

## 2. Hardware

| Component | Verified value |
|---|---|
| CPU | Intel Core i5-1035G1, 4 cores / 8 threads, 1.0 GHz base (laptop) |
| RAM | 15.8 GB usable |
| GPU 1 | Intel UHD Graphics (integrated) |
| GPU 2 | NVIDIA GeForce MX230, **2 GB VRAM**, Pascal architecture (compute capability 6.1) |
| NVIDIA driver | 577.00, supports CUDA runtime up to 12.9 (`nvidia-smi`) |
| GPU temperature at idle | 73 °C in P8 (idle) state — sustained training may throttle |

## 3. Disk space

| Drive | Free |
|---|---|
| C: | **20.3 GB** (tight — pip cache and temp files default to C:) |
| G: (project) | 88.6 GB |
| E: | 40.8 GB |

## 4. Python

| Interpreter | Path | Notes |
|---|---|---|
| `python` (bare command) | WindowsApps Store alias | **Broken** — prints "Python was not found". Do not rely on bare `python`. |
| Python 3.13.6 (64-bit) | `C:\Users\branded\AppData\Local\Programs\Python\Python313\python.exe` | pip 26.2.1, sqlite 3.50.4, `venv` available. 40 packages globally. |
| Python 3.14.2 (64-bit) | `C:\Users\branded\AppData\Local\Python\pythoncore-3.14-64\python.exe` | Default for `py` launcher. Not used by this project. |

**Decision:** use Python 3.13.6 via `py -3.13` (or the full path) to create a project-local `.venv`.

## 5. Tools

- Git 2.56.0 — available.

## 6. Package compatibility (checked against PyPI and download.pytorch.org)

All have Windows wheels for Python 3.13 (cp313):

| Package | Latest version | Licence |
|---|---|---|
| torch | 2.14.1 (CPU and `cu126` builds exist for cp313; `cu128` index stops at 2.11.0) | BSD-style |
| torchvision | 0.29.1 | BSD |
| ultralytics | 8.4.184 | **AGPL-3.0** |
| opencv-python-headless | 5.0.0.93 | Apache 2.0 |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| scikit-image | 0.26.0 | BSD |
| streamlit | 1.66.1 | Apache 2.0 |
| numpy | 2.5.4 | BSD |
| pandas | 3.1.0 | BSD |
| matplotlib | 3.11.2 | PSF-based |
| pytest | 9.1.1 | MIT |

### GPU / CUDA risk

The MX230 is Pascal (sm_61). Recent PyTorch CUDA builds have been dropping Pascal kernels; this is **unverified** for the `cu126` 2.14.1 build until it is installed and `torch.cuda.get_arch_list()` is checked. Plan: install, test a real CUDA tensor operation, and fall back to an older `cu126` torch release or CPU if Pascal is unsupported. CPU inference will work regardless.

## 7. Dataset — RDD2022 (verified via figshare API)

| Item | Finding |
|---|---|
| Title | RDD2022 – The multi-national Road Damage Dataset released through CRDDC'2022 |
| DOI | 10.6084/m9.figshare.21431547.v1 |
| Licence | **CC BY 4.0** (attribution required; commercial use allowed with attribution) |
| Download | Single zip `RDD2022_released_through_CRDDC2022.zip`, **13.26 GB** |
| Range requests | **Supported** (HTTP 206) — individual country folders can be extracted without downloading the whole zip |
| Annotation format | Pascal VOC XML (`train/annotations/xmls/*.xml`) |
| Label map (`label_map.pbtxt`) | 1 = D00, 2 = D10, 3 = D20, 4 = D40 |
| Official `test` folders | Images only — **no annotations**. Our test split must be carved from `train`. |

Labelled images per subset (from the official file list):

| Subset | Labelled train images | Unlabelled test images |
|---|---|---|
| China_Drone (aerial view) | 2,401 | — |
| China_MotorBike | 1,977 | 500 |
| Czech | 2,829 | 709 |
| India | 7,706 | 1,959 |
| Japan | 10,506 | 2,627 |
| Norway | 8,161 | 2,040 |
| United_States | 4,805 | 1,200 |
| **Total** | **38,385** | **9,035** |

Not yet verified (requires actual XML files): whether XMLs contain extra classes beyond the four in the label map, image resolutions per country, instance counts per class, and images with zero annotations.

Pakistan is **not** among the source countries.
