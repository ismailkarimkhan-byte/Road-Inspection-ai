# Qualitative Check on Local Bahawalpur Photographs

**Status:** Done 2026-11-04. **This is a qualitative check, not a test set**: 3 photos, no annotated boxes, no accuracy is claimed.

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

## Result with the deployed model (`best-9d223a2c6364`, 512 px, as in the app)

| Photo | conf ≥ 0.10 | conf ≥ 0.25 (app default) | conf ≥ 0.50 |
|---|---|---|---|
| 111857 park-side | none | none | none |
| 114929 market | none | none | none |
| 115014 cracked | D00 0.12 (on real cracks) | **none** | none |

- **No false alarms** on the two roads without clear damage.
- **The heavily cracked road was missed** at the app's threshold. The only box (0.12) lies on real cracks but is far too uncertain.

## Exploratory: input resolution (same model, not retrained)

The photos are 3072 × 4080 px and are reduced to 512 px for the model, so hairline cracks become 1–2 px wide.

| Photo / view at conf ≥ 0.25 | 512 px | 1024 px | 1280 px |
|---|---|---|---|
| 115014 full photo | none | D20 0.34, D20 0.28 | D00 0.43 |
| 115014 lower half (road surface) | D00 0.45 | D00 0.34 | none |
| 114929 full photo (no clear damage) | none | D20 0.28 (possible false alarm) | none |
| 111857 (both views) | none | none | none |

Interpretation:
- Making cracks larger in the model's view (cropping, or larger input) **sometimes** recovers detections on the cracked road.
- The effect is **inconsistent**, and it introduced one possible false alarm, because the model was trained at 512 px.
- The main crack network in the middle distance was still mostly missed.

## Conclusion

The local photos repeat the pattern seen on the Indian dashcam test images:
- the model avoids false alarms on sound roads
- it **misses real, visible cracking** when the cracks are thin and small in a wide view

The likely remedies are retraining at higher resolution and including locally collected, annotated images. Three photos cannot measure accuracy. A properly sized and annotated local set remains the most valuable next step.

Reproduce: `scripts/analyse_local_photos.py`, then `scripts/local_resolution_check.py`. The summary without images or metadata is in `docs/report/data/local_check_summary.json`.
