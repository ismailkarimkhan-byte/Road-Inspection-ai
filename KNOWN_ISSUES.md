# Known Issues and Risks

| ID | Issue | Impact | Status | Mitigation |
|---|---|---|---|---|
| KI-001 | Bare `python` command resolves to a broken Microsoft Store alias | Commands fail | Open | Use `py -3.13` or `.venv\Scripts\python.exe`. Optionally disable the alias in Settings → Apps → Advanced app settings → App execution aliases (your choice). |
| KI-002 | MX230 is Pascal (sm_61), 2 GB VRAM | Limited training speed | **Resolved for support** (2026-10-23): torch 2.14.1+cu126 includes sm_61; CUDA/cuDNN/AMP verified. Speed remains modest. | Use AMP, imgsz 512, batch ≤ 8. |
| KI-003 | **MX230 is thermally throttled during training**: driver target temperature 75 °C; GPU idles at ~75 °C; under load the SM clock is held at 139 MHz (SW Thermal Slowdown active) | GPU training ~0.87 s/img, **slower than the CPU** (~0.33 s/img) | Open (hardware) | Train on the CPU (D-013), or improve cooling (clean vents/fan, cooling pad, raised rear, cooler room) and re-measure; never change driver thermal limits. See docs/phase5_training_timing.md. |
| KI-017 | Project data is on a 5,400 rpm HDD (G:) | Slower image loading | Open (minor) | Not the current bottleneck (GPU 100 % busy, CPU training dominated by compute). |
| KI-012 | D10 (transverse crack) nearly absent in India: 68 boxes in total, 47 train / 14 val / 7 test | The detector will barely learn D10; D10 test metrics are meaningless | **Resolved** 2026-10-23 (D-011) | Added United_States and China_MotorBike: D10 is now 4,459 boxes (2,969 / 722 / 768). The India-only HOG+SVM had D10 F1 = 0.00 on 7 test patches, which confirmed the problem. |
| KI-015 | Combined data mixes three cameras/domains with different class mixes (India pothole-heavy; US/China crack-heavy) | Models may use "domain style" as a shortcut | Open | Report per-country metrics in Phase 5. |
| KI-016 | US images carry a "Google" watermark (likely Street View) | Possible extra attribution/terms for public display | Open | Attribute; check terms before public portfolio use (docs/dataset.md §7). |
| KI-013 | Same road locations recur across the India data; residual similarity: 36–41 % of val/test images are within 60/256 bits of a train image | India test metrics may be optimistic | Open (mitigated) | Group-level splits (D-010), measured residual similarity, and a planned cross-country test. |
| KI-014 | Classical edges/thresholds respond to background (buildings, clouds, text) more than to faint cracks on real photos | The lab demonstrates effects but does not detect damage | Inherent (documented) | Use as motivation for learned models; ROI and parameter tuning in the UI. |
| KI-011 | figshare/S3 throttles downloads: ~5–8 KB/s per connection, ~40–45 KB/s total with 8–16 connections (measured 2026-10-23; other servers gave ~280 KB/s at the same time) | India (527 MB) takes ~3 h; Japan (1.07 GB) would take ~7 h | Open | Parallel, resumable segment downloader (`src/data/remote_zip.py`); run detached; re-run the same command to resume after any interruption. |
| KI-009 | Ultralytics installs `opencv-python` alongside `opencv-python-headless` (both 5.0.0.93) | Two packages provide `cv2`; harmless while versions match | Open | Keep both pinned to the same version. |
| KI-010 | Ultralytics' global default `datasets_dir` is `G:\Python\datasets` (outside the project) | Accidental writes outside project | Open | Always pass absolute dataset YAML paths from our config. |
| KI-004 | Drive C: has only 20.3 GB free | pip cache / temp files could fill C: | Open | Set `PIP_CACHE_DIR` to G: for installs; keep data on G:. |
| KI-005 | RDD2022 has no Pakistani images | Cannot claim validated performance on Pakistani roads | Open (inherent) | State in UI/report; optional separate evaluation on properly sourced local photos. |
| KI-006 | Official RDD2022 test sets are unlabelled | Cannot use them for metrics | Open (inherent) | Carve test split from labelled train data. |
| KI-007 | Ultralytics is AGPL-3.0 | Restricts closed-source commercial use | Open | Documented (D-005). |
| KI-008 | Project title not yet approved by instructor | Paperwork mismatch | Open | **Get instructor approval before submitting revised paperwork.** |
