# Presentation — Slide Outline (≈ 15 slides, ≈ 12–15 minutes)

⏳ = waits for detector results. All numbers come from repository files, never from memory.

1. **Title.** Project title (pending approval), course, student, instructor, date.
2. **Problem.** Damaged roads are costly and unsafe; manual surveys are slow and subjective. Photo of a damaged road (use one we are allowed to show).
3. **Goal and honest scope.** Screen photos for visible damage. Explicitly *not*: severity, size, age, structural safety, validated Pakistani performance.
4. **Four subjects in one system.** DIP → classical ML → deep learning → computer-vision app (diagram from docs/architecture.md).
5. **Data: RDD2022.** Countries used, 14,488 images, four classes with an example of each, CC BY 4.0.
6. **Data problems we found and fixed.**
   - Ten labels where four were expected (1,649 boxes excluded and counted)
   - D10 scarcity in India (68 boxes), fixed by adding countries chosen with a remote label scan
   - Same-location leakage: chained 64-bit hashes vs 256-bit grouping (show the 1,495-image group example)
7. **Image-processing lab.** CLAHE, Canny and threshold on a real photo. Key insight: classical operations respond to clouds, text and lane markings → motivation for learning.
8. **HOG + SVM baseline.** How patches are made (diagram). Test macro-F1 0.555; per-class bars; D10 0.00 → 0.53 after adding countries.
9. **What the baseline gets wrong.** Misclassified gallery: lane markings → cracks; D20 ↔ D00.
10. **YOLO11n detector.** Transfer learning from COCO; settings; why the CPU (GPU throttled to 139 MHz, with measurements).
11. **Detector results ⏳.** Test P/R/mAP50/mAP50–95; per-class table.
12. **Per-country results and errors ⏳.** Domain differences; false-alarm and missed-damage examples.
13. **Live demo** (docs/demo_script.md).
14. **Limitations and ethics.** Engineering limits, no Pakistani validation, licensing, privacy, over-trust.
15. **Conclusion and future work ⏳.** What worked, what didn't, next steps (local dataset, better hardware, Portfolio Edition).

**Backup slides:** testing (≈ 200 automated tests), reproducibility (commands, seeds, git tags), residual leakage table, timing tables.
