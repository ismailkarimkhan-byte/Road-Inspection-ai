# Qualitative Check on Local Bahawalpur Photographs

**Status:** Done 2026-11-04; re-run 2026-11-06 with the fine-tuned model and the resizing fix (D-017). **This is a qualitative check, not a test set**: 3 photos, no annotated boxes, no accuracy is claimed.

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

## Result with the deployed model (`best-ecdf1d968141`, 640 px, resizing fix applied)

| Photo | conf ≥ 0.10 | conf ≥ 0.25 (app default) | conf ≥ 0.50 |
|---|---|---|---|
| 111857 park-side | none | none | none |
| 114929 market | none | none | none |
| 115014 cracked | D20 0.39, D20 0.25, D20 0.12, D40 0.10 | **D20 0.39, D20 0.25** | none |

- **The cracked road is now flagged** at the default threshold. The larger box covers the visible crack network. The boxes are coarse and do not outline each crack.
- **No false alarms** on the two roads without clear damage, even at 0.10.
- Confirmed by uploading all three original photos in the running app (2026-11-06).
- Informal rickshaw photo (640 × 480, unknown source, not evidence): no box at 0.25. The fix does not apply to a photo this small.

## How the bug was found (D-017)

WhatsApp copies of the same photos (963 × 1280) did better than the originals: D20 0.41 and 0.27 on the cracked road. The cause was resizing. The detection library shrank a 4,080-px photo to 640 px in one bilinear step, which samples only a few source pixels and can erase cracks a few pixels wide. The app now area-averages photos more than twice the input size down to the input size. The largest dataset image is 720 px, so **no validation or test result changes**.

| Cracked photo, default model at conf ≥ 0.25 | Result |
|---|---|
| Original, before the fix | none (best box D20 0.19) |
| WhatsApp copy | D20 0.41, D20 0.27 |
| Area-averaged to 640 / 960 / 1280 px | D20 0.39, 0.25 / D20 0.42, 0.26 / D20 0.38, 0.25 |
| Area-averaged to 1920 px | none (best box D20 0.23) |

## Other approaches tried

- **1280 px input (D-015):** rejected under a rule fixed in advance. Validation mAP@50 fell from 0.557 to 0.305.
- **Full-resolution tiles (D-016):** scores rose, but boxes landed on plain asphalt on all 3 photos, so they were not adopted.
- **Previous model (`best-9d223a2c6364`, 512 px, before the fix):** only D00 0.12 on the cracked road.

## Conclusion

The three photos now give sensible results, **but they are not proof**: they are how the bug was found, and they have no annotated boxes. New photos are needed to measure real performance on local roads (`docs/local_photo_guide.md`). Three photos cannot measure accuracy.

## New test: 26 photos from One Unit, Bahawalpur (10 Nov 2026, D-019)

Taken after the fix and never used for development. The student sorted them into `cracked` (17) and `sound` (9) before the model saw them, and that folder is the answer. The deployed model was run once at conf 0.25 (`scripts/one_unit_check.py`, `docs/report/data/one_unit_check.json`).

| Folder | Photos | With ≥ 1 box |
|---|---|---|
| cracked | 17 | **16** |
| sound | 9 | **1** |

- Boxes checked by eye: mostly on the visible cracking, often 0.6–0.85, nearly all D20.
- Mistakes: lane with potholes (104250) missed; dark patch on a sound road (104149) flagged as D10; broken patch with missing surface (104300) called D20, not D40.
- The two 103411 "cracked" photos show little clear damage; counted as sound, the result is 14/15 and 3/11.
- Limits: one area, one afternoon, one phone, whole-photo scoring, no box labels.

Reproduce: `scripts/analyse_local_photos.py`, then `scripts/local_resolution_check.py`. The summary without images or metadata is in `docs/report/data/local_check_summary.json`.
