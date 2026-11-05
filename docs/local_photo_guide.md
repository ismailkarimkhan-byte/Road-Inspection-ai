# Local Road Photo Guide

**Goal:** 20–30 new photos of real roads, first to measure a real score on Pakistani roads with the resizing fix (D-017), and then, if the score shows it is needed, to teach the model what local asphalt and cracks look like.

## What to take

| Folder in `data/local_pakistan/new_photos/` | How many | What it shows |
|---|---|---|
| `cracked/` | 10–15 | Clearly visible cracks or potholes |
| `sound/` | 10–15 | Road with no clear damage, including rough or dusty asphalt |

**Take sound roads as seriously as cracked ones.** They teach the model that rough asphalt is not damage, which is the mistake it makes now.

## Rules

1. **Use at least 8 different roads,** with no more than 4 photos from any one road. Some roads will be kept out of training for testing, and a test road must be one the model has never seen.
2. **Keep the road filling most of the picture,** with little sky. Hold the phone at chest height and point it down the road at a downward angle.
3. **Vary the distance:** some cracks about 1–2 metres away, others about 5 metres away.
4. **Take photos in daylight.** Avoid sunset, strong glare, heavy shadow and rain.
5. **Keep the phone still** and check that the photo is sharp. Use the normal camera, with no filter or zoom.
6. **Copy the original files from the phone with a cable or Google Drive, not WhatsApp.** WhatsApp shrinks photos, and the results need to reflect real originals.

## Safety and privacy

- **Stay safe from traffic.** Use the road edge or a quiet road, and never step into traffic for a photo. Going with a friend is a good idea.
- **Keep people and number plates out of the picture** where you can. Ask first if you are photographing near someone's shop or home.
- The photos stay on this laptop. They are never pushed to GitHub, and their GPS data is not used.

## Please record

For each road, note its name or area, and the date. A plain text file named `roads.txt` in `new_photos/` is enough, for example:

```text
PXL_20261107_0930.jpg  Circular Road, near the bus stop, 7 Nov
```

## What happens next

Copy the photos into the folders and tell Claude. Claude then:

1. checks that they are sharp and usable
2. chooses the test roads before any labelling, and keeps them out of training
3. sets up the labelling tool, where you confirm or correct the damage boxes
4. measures the current model on the test roads and reports the real score, whatever it is
5. fine-tunes the model only if that score shows it is needed (about 15 hours or more on the laptop), using a pass/fail rule written down in advance
