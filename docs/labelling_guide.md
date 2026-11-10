# Labelling Guide for the Local Photos

**Who labels:** the student. Labels are the "correct answers" the model is scored against, so they must be your own judgement. The tool shows no model suggestions, so the model cannot influence them. You are not an engineer, so label only damage you can clearly see.

**These 26 photos (One Unit, Bahawalpur, 10 Nov 2026) are a test set only (D-019).** The model is scored on them and never trained on them.

**Time:** about 1–2 hours for 26 photos. You can stop at any time with Esc: the tool saves your work and reopens at the first unlabelled photo.

## Start the tool

```bash
.venv\Scripts\python.exe scripts\label_photos.py
```

## Keys

| Key | Action |
|---|---|
| 1 / 2 / 3 / 4 | Choose the class: D00 / D10 / D20 / D40 |
| Drag with the mouse | Draw a box in the chosen class |
| Right-click a box | Delete it |
| Z | Undo the last box |
| → or N | Save and go to the next photo |
| ← or P | Save and go back |
| Esc | Save and quit |

## What to box

| Class | What it is | How to box it |
|---|---|---|
| **D00** longitudinal crack | A single crack running **along** the road | One box along the whole crack. A long crack can be one long, thin box. |
| **D10** transverse crack | A single crack running **across** the road | One box across the crack |
| **D20** alligator crack | A **network** of connected cracks, like crocodile skin | **One box around the whole cracked area**, not one per crack |
| **D40** pothole | A hole where the road surface is missing | One box per pothole |

## Rules

1. **Box every damaged area you can clearly see.** If you can't tell whether something is damage, don't box it.
2. **Fit the box closely** around the damage, with little extra road inside it.
3. **Don't box** repair patches, manholes, painted lines, skid marks, oil stains, shadows, sand, or the edge where the road meets the kerb.
4. **Far away damage:** box it only if you can still tell what it is.
5. **A photo with no damage** has no boxes. Just press → to save it as "no damage".
6. **Ignore which folder a photo is in.** If a "cracked" photo shows no clear damage, leave it without boxes. If a "sound" photo shows damage, box it.
7. **Be consistent.** Label the last photo the same way as the first.

The labels are saved in `data/local_pakistan/new_photos/labels/`. They stay on this laptop and are never uploaded.
