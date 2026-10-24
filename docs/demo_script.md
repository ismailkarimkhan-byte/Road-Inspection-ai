# Demonstration Script (≈ 5 minutes)

**Status:** Draft. Rehearse once the trained detector is deployed (`scripts/deploy_detector.py`).

## Before the demo (do 10 minutes beforehand)
1. Laptop on mains power; close other heavy programs. Do not demo while training is running.
2. Start the app: `.venv\Scripts\python.exe -m streamlit run app.py`, then open http://localhost:8501.
3. Open *Analyse road image* once and analyse any image, so the model is loaded and warmed up.
4. Prepare a folder with 3 test images, **chosen in advance from the test split** and noted in this file:
   - (a) a clear detection, e.g. a pothole
   - (b) a hard case with a known error, e.g. a lane marking false alarm (from the error galleries)
   - (c) an image with no damage
   Fill in the file names after deployment: ⏳
5. Have the HTML report of one saved inspection ready, in case of trouble.

## Script
| Time | Action | What to say |
|---|---|---|
| 0:00 | *Overview* page | "One system, four techniques. It screens photos for visible damage; it does not replace an engineer." |
| 0:30 | *Image-processing lab*: upload image (a); pick CLAHE → Gaussian blur → Canny | "CLAHE makes the crack visible to us, but Canny also fires on buildings and markings. That's why we need learning." |
| 1:30 | *Analyse*: upload image (a), threshold 0.25 | Point at boxes, classes, confidences, counts, inference time, model version. "Confidence is a model score, not a probability." |
| 2:15 | Move the threshold to 0.6, then 0.1 | "Higher means fewer false alarms but more misses. This is the precision–recall trade-off." |
| 2:45 | Upload image (b) | "Here's a typical mistake: a lane marking looks like a crack." |
| 3:15 | Upload image (c) | "No detections, but that does not prove the road is undamaged." |
| 3:30 | Add a location and notes, then *Save inspection*; open *Saved inspections* | "AI output and human notes are stored separately; you can edit only your notes." |
| 4:00 | *Reports*: download and open the HTML report | "Every report carries the model version, settings and limitations." |
| 4:30 | *Model evaluation* | Test mAP per class and per country; HOG+SVM baseline; "different tasks, not directly comparable." |

## If something goes wrong
- Connection error: restart Streamlit (step 2).
- Slow first result: it is the one-off warm-up. Wait, then continue.
- If the app fails entirely, show the saved HTML report and the evaluation figures from `models/detector/runs/<run>/test_eval/`.
