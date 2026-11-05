# Demonstration Script (≈ 5 minutes)

**Status:** Updated 2026-11-06 for deployed model `best-ecdf1d968141` (640 px). Same three images as before; the scores changed (see "Rehearsal record" at the end).

## Demo images (chosen by `scripts/select_demo_images.py` from the TEST split; files in `outputs/demo/`)

| Slot | File | What happens at confidence ≥ 0.25 | Talking point |
|---|---|---|---|
| (a) clear success | `a_clear_success_India_002714.jpg` | D00 0.36, D40 0.36, D20 0.35: all 3 annotated defects found, no false alarms | Works on an Indian road; three damage types at once |
| (b) typical mistake | `b_typical_mistake_United_States_002326.jpg` | D20 0.81 over a cracked area that the annotator labelled as 3 smaller cracks; D10 0.30 | "Error" by the metric, but the box covers real damage; also shows confidence ≠ correctness |
| (c) no damage | `c_no_damage_India_009875.jpg` | No detections | Absence of boxes does not prove the road is undamaged |

All three are RDD2022 images (CC BY 4.0, Arya et al.). Image (b) is Google Street View imagery, so show it with the attribution.
Optional, informal only: the student's own rickshaw-road photo (unknown source). Expect **no boxes** at 0.25, although the road is visibly broken: an honest example of domain shift.

## Before the demo (do 10 minutes beforehand)
1. Laptop on mains power; close other heavy programs. Do not demo while training is running.
2. Start the app: `.venv\Scripts\python.exe -m streamlit run app.py`, then open http://localhost:8501.
3. Open *Analyse road image* once and analyse any image, so the model is loaded and warmed up.
4. Open the folder `outputs\demo\` so the three demo images (table above) are ready to upload.
5. Have the HTML report of one saved inspection ready, in case of trouble.

## Script
| Time | Action | What to say |
|---|---|---|
| 0:00 | *Overview* page | "One system, four techniques. It screens photos for visible damage; it does not replace an engineer." |
| 0:30 | *Image-processing lab*: upload image (a); pick CLAHE → Gaussian blur → Canny | "CLAHE makes the crack visible to us, but Canny also fires on buildings and markings. That's why we need learning." |
| 1:30 | *Analyse*: upload image (a), threshold 0.25 | Point at the three boxes (alligator, longitudinal, pothole), counts, inference time, model version. "Confidence is a model score, not a probability." |
| 2:15 | Move the threshold to 0.5 | All three boxes (0.35–0.36) disappear. "Higher means fewer false alarms but more misses: here it misses everything. That's the precision–recall trade-off." Move it back to 0.25. |
| 2:45 | Upload image (b) | "A confident 0.81 box. The metric counts it as a mistake because the annotator drew three smaller boxes, but you can see the cracks. It also shows that a high score doesn't guarantee a correct answer." |
| 3:15 | Upload image (c) | "No detections, but that does not prove the road is undamaged." |
| 3:30 | Add a location and notes, then *Save inspection*; open *Saved inspections* | "AI output and human notes are stored separately; you can edit only your notes." |
| 4:00 | *Reports*: download and open the HTML report | "Every report carries the model version, settings and limitations." |
| 4:30 | *Model evaluation* | Test mAP per class and per country; HOG+SVM baseline; "different tasks, not directly comparable." |

## If something goes wrong
- Connection error: restart Streamlit (step 2).
- Slow first result: it is the one-off warm-up. Wait, then continue.
- If the app fails entirely, show the saved HTML report and the evaluation figures from `models/detector/runs/<run>/test_eval/`.

## Rehearsal record (2026-11-06, deployed model best-ecdf1d968141, GPU)

Run through the real pipeline (detector → saved inspection → HTML report) with a temporary database; the real `outputs/inspections.db` was not touched. **The upload itself was not clicked through in the browser this time**, so please rehearse the demo once yourself.

| Image | At 0.25 | At 0.50 | Report shows model version |
|---|---|---|---|
| (a) | D00 0.36, D40 0.36, D20 0.35 | none | Yes |
| (b) | D20 0.81, D10 0.30 | D20 0.81 | Yes |
| (c) | none | none | Yes |

Timing was 47–215 ms per image in this run; a separate benchmark on mains power gave a warm median of 50 ms (GPU) and 107 ms (CPU). Timing varies with the laptop's temperature and power state.

## Earlier rehearsal record (2026-10-27, previous model best-9d223a2c6364, GPU)

Run on a separate app instance with a temporary database (`ROAD_AI_CONFIG`), so the real `outputs/inspections.db` was not touched (still 0 records afterwards).

| Step | Expected | Observed |
|---|---|---|
| Upload (a) at 0.25 | 3 detections | 3 detections (D20 0.56, D00 0.45, D40 0.29), 166 ms |
| Threshold 0.50 | 1 detection | 1 detection |
| Save with location and notes | Saved | "Saved as inspection #1" |
| Upload (b) | 2 detections | 2 detections |
| Upload (c) | 0 + "No damage was detected" message | 0 + message shown |
| Saved inspections page | Record visible, model version, Road age Unknown | As expected |
| Reports → Preview | Report with model version, 3 detections, user note, limitations | As expected |

Timing varies (166–469 ms per image) with the GPU's temperature. The "Download" buttons were not clicked during rehearsal; report generation is also covered by automated tests.
