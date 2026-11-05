# Qualitative Check on Local Bahawalpur Photographs

**Status:** Done 2026-11-04; re-run 2026-11-06 with the fine-tuned model. **This is a qualitative check, not a test set**: 3 photos, no annotated boxes, no accuracy is claimed.

## Photos

Taken by the student on **3 November 2026, 16:18–16:50 PKT, Bahawalpur**, with a Google Pixel 7. The date, time and camera come from the photo metadata; the exact road names are still to be confirmed by the student. Originals are in `data/local_pakistan/photos/` (local only, never pushed). The records are in `data/local_pakistan/photo_records_filled.csv`.

Privacy:
- The originals contain GPS metadata, which was not read or used.
- Derived images are re-encoded without metadata.
- The city-market photo shows identifiable people and a readable number plate, so it must not appear in the report or slides without blurring and consent.

| Photo | Scene | Damage visible (Claude's visual description, not an engineer's; to be confirmed by the student) |
|---|---|---|
| 111857 | Two-lane road beside a park | Worn surface, exposed aggregate (ravelling), sand cover, old/new asphalt joint; **no clear cracks or potholes** |
| 114929 | Busy city market road | Mostly sound, worn and patched areas, a transverse patch joint; **no clear cracks or potholes** |
| 115014 | Divided road at sunset | **Extensive cracking**: longitudinal and transverse cracks and an alligator-like network; repaired patches further ahead |

## Result with the deployed model (`best-ecdf1d968141`, 640 px, as in the app)

| Photo | conf ≥ 0.10 | conf ≥ 0.25 (app default) | conf ≥ 0.50 |
|---|---|---|---|
| 111857 park-side | none | none | none |
| 114929 market | none | none | none |
| 115014 cracked | D20 0.19 (on the real crack network) | **none** | none |

- **No false alarms** on the two roads without clear damage.
- **The heavily cracked road is still missed** at the app's threshold. The only box (0.19) lies on the real crack network but is too uncertain.
- Previous model (`best-9d223a2c6364`, 512 px): same outcome, with D00 0.12 as its only box.
- Informal rickshaw photo (unknown source, not evidence): the previous model drew D20 0.31; the new model draws **nothing** at 0.25.

## Exploratory: input resolution (same model, not retrained)

The photos are 3072 × 4080 px and are reduced to the model's input size, so hairline cracks stay very thin.

| Photo / view at conf ≥ 0.25 | 640 px | 1024 px | 1280 px |
|---|---|---|---|
| 115014 full photo | none | D20 0.40 | D20 0.36, D10 0.28 |
| 115014 lower half (road surface) | none | none | none |
| 114929 (both views, no clear damage) | none | none | none |
| 111857 (both views) | none | none | none |

Previous model, for comparison:

| Photo / view at conf ≥ 0.25 | 512 px | 1024 px | 1280 px |
|---|---|---|---|
| 115014 full photo | none | D20 0.34, D20 0.28 | D00 0.43 |
| 115014 lower half (road surface) | D00 0.45 | D00 0.34 | none |
| 114929 full photo (no clear damage) | none | D20 0.28 (possible false alarm) | none |
| 111857 (both views) | none | none | none |

Interpretation:
- A larger input **sometimes** recovers detections on the cracked road when the full photo is used.
- Cropping to the road surface no longer helps, although it did for the previous model. The effect of size and framing is **inconsistent**.
- The possible false alarm on the market road no longer appears. One photo cannot show whether this is a real improvement.

## A 1280 px option was tested and rejected (D-015)

On these 3 photos, 1280 px found the cracks at conf ≥ 0.25 with no false alarms. Under a rule fixed in advance, it was then tested on the 2,174 validation images: mAP@50 fell from 0.557 to 0.305 (allowed drop: 0.10), so it was **not added to the app**. The dataset images are much smaller than phone photos, so this does not settle how 1280 px behaves on phone photos, but 3 unannotated photos cannot justify the option.

For now, the app's confidence slider can be lowered. At 0.15 the cracked road shows D20 0.19 and the other two photos stay clean, but a lower threshold can bring more false alarms on other photos.

## Conclusion

The local photos repeat the pattern seen on the Indian dashcam test images:
- the model avoids false alarms on sound roads
- it **misses real, visible cracking** when the cracks are thin and small in a wide view

Fine-tuning at 640 px did not remove this weakness. The most likely remedy is locally collected, annotated training images. Three photos cannot measure accuracy. A properly sized and annotated local set remains the most valuable next step.

Reproduce: `scripts/analyse_local_photos.py`, then `scripts/local_resolution_check.py`. The summary without images or metadata is in `docs/report/data/local_check_summary.json`.
