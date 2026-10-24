# Academic Report — Outline and Draft

**Working title:** Intelligent Road Inspection and Damage Assessment for Pakistani Roads
*(⚠ Not yet approved by the instructor. Confirm before submission.)*

Course DSCS-453 Artificial Neural Network & Deep Learning · The Islamia University of Bahawalpur · Instructor: M. Sohail Sajid · Student: Ismail Karim Khan

**Drafting rules**
- Every number must come from a file in the repository (metrics JSON, summary JSON, logs). The source file is noted in brackets.
- Sections marked ⏳ wait for detector results. Do not fill them with estimates.
- Citations marked ✔ were checked against the source during the project. Citations marked ☐ must be checked against the original paper before submission.
- Suggested length: about 20–30 pages including figures. The brief does not specify a length, so confirm with the instructor.

---

## Abstract ⏳
About 200 words: problem, approach (DIP + HOG/SVM + YOLO11n + app), data (RDD2022: India, China, US; 14,488 images), key test results, main limitation (not validated on Pakistani roads). Write last.

## 1. Introduction (draft)
Road-surface damage such as cracks and potholes reduces safety and raises vehicle and maintenance costs. Manual visual surveys are slow, subjective and hard to repeat across large networks. Smartphone and dashcam imagery combined with computer vision offers a low-cost way to *screen* roads for visible damage and prioritise where engineers should look. This project builds and evaluates such a screening system and is explicit about what a photograph cannot tell us.

## 2. Problem statement (draft)
Given a road photograph, (a) detect and localise visible damage of four RDD2022 categories (longitudinal crack D00, transverse crack D10, alligator crack D20, pothole D40), (b) record the result as a traceable inspection, and (c) demonstrate and compare classical and deep-learning approaches. The system must not claim road age, physical size, engineering severity or structural safety, which cannot be established from a single image without calibration or field data.

## 3. Objectives and scope
1. Demonstrate digital image processing (OpenCV laboratory).
2. Build a classical ML baseline (HOG features + linear SVM) with valid patch labels.
3. Fine-tune a deep object detector (YOLO11n, PyTorch) with transfer learning.
4. Provide a computer-vision application: upload, detect, visualise, count, store, report.
5. Evaluate rigorously: leakage-aware splits, held-out test set, per-class and per-country metrics, error analysis.

**Out of scope:** severity rating, physical measurement, structural assessment, validated performance on Pakistani roads.

## 4. Related work

**All references were verified on 2026-10-25. See `docs/report/references.md`.** Key changes from the original list:
- RDD2022 is now formally published in *Geoscience Data Journal* (2024, doi 10.1002/gdj3.260); cite that rather than only the arXiv preprint.
- YOLO11 is cited as Jocher & Qiu (2024) software v11.0.0, as recommended by Ultralytics.
- PyTorch, scikit-learn and scikit-image were added.

The table below is the original draft list, kept for history.
| Topic | Source | Status |
|---|---|---|
| RDD2022 dataset and CRDDC'2022 | Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic road damage detection.* arXiv:2209.08538 | ✔ arXiv ID, authors and dataset DOI checked via figshare metadata; ☐ re-check title wording |
| Smartphone road-damage detection (origin of the D00–D40 scheme) | Maeda, H., Sekimoto, Y., Seto, T., Kashiyama, T., Omata, H. (2018). Road damage detection and classification using deep neural networks with smartphone images. *Computer-Aided Civil and Infrastructure Engineering*, 33(12) | ☐ |
| HOG | Dalal, N., Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005* | ☐ |
| SVM | Cortes, C., Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3) | ☐ |
| YOLO (original) | Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. *CVPR 2016* | ☐ |
| Ultralytics YOLO11 (software) | Jocher, G., Qiu, J. Ultralytics YOLO11, version 8.4.184 used, AGPL-3.0, github.com/ultralytics/ultralytics | ☐ check the recommended citation in the repository |
| COCO (pre-training data) | Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context. *ECCV 2014* | ☐ |
| CLAHE | Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV* | ☐ |
| Canny edge detector | Canny, J. (1986). A computational approach to edge detection. *IEEE TPAMI*, 8(6) | ☐ |
| Perceptual hashing (dHash) | Krawetz, N. "Kind of Like That" (blog, 2013), the commonly cited dHash description | ☐ informal source; cite as a web resource |

## 5. Dataset and preparation (draft from docs/dataset.md)
- Source, licence (CC BY 4.0), acquisition by HTTP range requests, figshare throttling. [docs/dataset.md §1–2]
- Inspection: 10 labels in India, 4 kept, 1,372 India + 277 China `Repair` = 1,649 boxes excluded and counted; D10 scarcity in India (68). [outputs/dataset_inspection/*.json]
- Remote XML scan used to choose additional countries; estimate vs actual D10 counts. [remote_scan JSON]
- Leakage-aware split: 64-bit dHash chaining failure → 256-bit dHash ≤ 50; residual similarity table. [docs/dataset.md §5, §7]
- Final split table. [data/processed/rdd_combined_v1/summary.json]
- **Figures:** label check sheet; same-location groups; dHash pair examples.

## 6. System architecture (from docs/architecture.md)
- Offline pipeline vs app diagram; module table; SQLite ER diagram; privacy and safety design.

## 7. Methodology
7.1 Image processing laboratory [docs/methodology_image_processing.md]
7.2 HOG + SVM baseline: patch rules, features, model selection [docs/methodology_classical_ml.md §1–5]
7.3 YOLO11n detector: transfer learning, configuration, hardware constraints [docs/methodology_deep_learning.md §1–5]
7.4 Evaluation protocol [docs/methodology_deep_learning.md §6]

## 8. Implementation
Technology stack and versions [requirements.txt]; application pages with screenshots; testing strategy (≈ 200 tests, smoke tests) [docs/installation_and_testing.md]; reproducibility (seeds, manifests, git tags v0.1–v0.3).

## 9. Experimental setup
Hardware (i5-1035G1, 16 GB, MX230) and the thermal-throttling finding; software versions; training time. [docs/phase1_gpu_benchmark.md, docs/phase5_training_timing.md]

## 10. Results and discussion
10.1 Image processing: qualitative findings on real photos (CLAHE helps visibility; edges and thresholds respond to background). [docs/methodology_image_processing.md]
10.2 HOG+SVM: test macro-F1 0.555, per-class table, per-country table, confusion matrix, India-only vs combined (D10 0.00 → 0.53), error themes (lane markings). [models/hog_svm/rdd_combined_v1_20261023_2025/metrics.json, per_country.json]
10.3 YOLO11n ⏳: test P/R/mAP50/mAP50–95, per class, per country, PR curves, confusion matrix, operating-point error analysis, galleries, speed. [test_evaluation.json]
10.4 Discussion ⏳: why classification and detection metrics are not comparable; per-country differences and domain shift; effect of class imbalance; residual leakage caveat.
10.5 Qualitative check on local photos ⏳ (only if properly sourced photos with provenance exist; otherwise state that none were available).

## 11. Limitations and ethical considerations
- Engineering limits (single source: src/inspection/limitations.py).
- No Pakistani data; possible domain shift (camera, road type, lighting, traffic).
- Label noise and class definitions; confidence not calibrated.
- Licensing: RDD2022 CC BY 4.0; US images appear to be Google Street View; YOLO AGPL-3.0.
- Privacy: images may contain people and vehicle plates. The app processes locally and stores only what the user saves.
- Risk of over-trust: the UI and reports repeat the disclaimer on every result.

## 12. Conclusion and future work ⏳
Future work candidates: larger model or image size on adequate hardware; a properly collected and annotated Pakistani test set; calibration; severity estimation with engineer-annotated data; GPS and road-section history (Portfolio Edition).

## References
Formatted from §4 after verification (☐ → ✔).

## Appendices
A. Reproduction commands [docs/installation_and_testing.md §3] · B. Configuration file · C. Test list · D. Decision log [DECISIONS.md]
