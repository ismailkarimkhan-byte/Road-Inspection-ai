"""Extra figures for the subject presentations (docs/presentation/subjects/figures/).

Usage:  .venv\\Scripts\\python.exe scripts\\make_subject_figures.py
Only public RDD2022 images and synthetic images are used; the student's own photos are never included.
Nothing outside the output folder is written.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.feature import hog  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.evaluation.matching import yolo_to_boxes  # noqa: E402

TEXT, MUTED = "#1F2529", "#5B6770"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 200})


def read(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def square_crop(img: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    pad = side
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    x1, y1 = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
    return big[y1:y1 + side, x1:x1 + side]


def fig_hog(ds: Path, hp: dict, out: Path) -> None:
    """A real crack patch, the 64 × 64 grey input, and its HOG gradient picture."""
    key, split = "India_006668", "train"
    img = read(ds / "images" / split / f"{key}.jpg")
    h, w = img.shape[:2]
    box = yolo_to_boxes((ds / "labels" / split / f"{key}.txt").read_text(encoding="utf-8"), w, h)[1]  # a D00 crack
    side = int(round(max(box.x2 - box.x1, box.y2 - box.y1) * 1.1))
    patch = square_crop(img, (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, side)
    grey = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (hp["size"], hp["size"]), interpolation=cv2.INTER_AREA)
    feats, vis = hog(grey, orientations=hp["orientations"], pixels_per_cell=(hp["pixels_per_cell"],) * 2,
                     cells_per_block=(hp["cells_per_block"],) * 2, block_norm="L2-Hys", visualize=True)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.3))
    for a, im, title in ((ax[0], cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), "1. Patch around a labelled crack"),
                         (ax[1], grey, f"2. Grey, {hp['size']} × {hp['size']} pixels"),
                         (ax[2], vis, f"3. HOG: {len(feats):,} numbers")):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None)
        a.set_title(title, fontsize=10, color=TEXT, loc="left")
        a.axis("off")
    fig.text(0.01, -0.02, f"RDD2022 {key} (CC BY 4.0). Each cell shows the strongest edge directions; the crack appears "
             "as a line of aligned strokes.", fontsize=8, color=MUTED)
    fig.savefig(out / "fig_hog_example.png")
    plt.close(fig)


def fig_patches(ds: Path, codes: list[str], names: dict[str, str], out: Path, per_class: int = 3) -> None:
    """Example training patches for each of the five classes the SVM learns."""
    rng = random.Random(11)
    labels = sorted((ds / "labels" / "train").glob("*.txt"))
    rng.shuffle(labels)
    picks: dict[str, list[np.ndarray]] = {c: [] for c in ["background", *codes]}
    for lbl in labels:
        if all(len(v) >= per_class for v in picks.values()):
            break
        img_path = next((ds / "images" / "train").glob(lbl.stem + ".*"))
        img = None
        boxes = []
        txt = lbl.read_text(encoding="utf-8")
        for b in yolo_to_boxes(txt, 1, 1):
            code = codes[b.cls]
            if len(picks[code]) < per_class and (b.x2 - b.x1) > 0.08:
                img = read(img_path) if img is None else img
                h, w = img.shape[:2]
                side = int(round(max((b.x2 - b.x1) * w, (b.y2 - b.y1) * h) * 1.1))
                picks[code].append(square_crop(img, (b.x1 + b.x2) / 2 * w, (b.y1 + b.y2) / 2 * h, side))
            boxes.append(b)
        if len(picks["background"]) < per_class and not boxes and lbl.stem.startswith("India"):
            img = read(img_path)
            h, w = img.shape[:2]
            side = int(h * 0.3)
            picks["background"].append(square_crop(img, w / 2, h * 0.8, side))
    rows = ["background", *codes]
    fig, ax = plt.subplots(per_class, len(rows), figsize=(10, 6.4))
    for j, code in enumerate(rows):
        for i in range(per_class):
            a = ax[i, j]
            a.imshow(cv2.cvtColor(cv2.resize(picks[code][i], (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            a.set_xticks([]), a.set_yticks([])
            if i == 0:
                a.set_title(code if code == "background" else f"{code}\n{names[code]}", fontsize=10, color=TEXT)
    fig.text(0.01, 0.0, "Random training patches from RDD2022 (CC BY 4.0): a square around each labelled box, and "
             "background squares that touch no box.", fontsize=8, color=MUTED)
    fig.savefig(out / "fig_patch_examples.jpg")
    plt.close(fig)


def fig_resize(out: Path) -> None:
    """Synthetic demonstration of the resizing bug: one-step bilinear vs area averaging."""
    rng = np.random.default_rng(3)
    h, w = 4080, 3072
    img = rng.normal(125, 10, (h, w)).clip(0, 255).astype(np.uint8)   # asphalt-like texture
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    for x0 in (900, 1500, 2100):                                       # meandering thin cracks, 3 px wide
        x, pts = float(x0), []
        for y in range(800, 3300, 40):
            x += rng.normal(0, 2.5)
            pts.append((int(x), y))
        cv2.polylines(img, [np.array(pts, np.int32)], False, 60, 3, cv2.LINE_8)
    small = (480, 640)
    s = 640 / h
    linear = cv2.resize(img, small, interpolation=cv2.INTER_LINEAR)
    area = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
    y0, x0, side = 1300, 700, 1600                                     # same region in all three panels
    crop_full = img[y0:y0 + side, x0:x0 + side]
    sy, sx, ss = round(y0 * s), round(x0 * s), round(side * s)

    def zoom(im):
        return cv2.resize(im[sy:sy + ss, sx:sx + ss], (512, 512), interpolation=cv2.INTER_NEAREST)

    fig, ax = plt.subplots(1, 3, figsize=(9, 3.6))
    for a, im, title in ((ax[0], cv2.resize(crop_full, (512, 512), interpolation=cv2.INTER_AREA),
                          "1. Phone photo (zoomed in)"),
                         (ax[1], zoom(linear), "2. One bilinear step"),
                         (ax[2], zoom(area), "3. Area averaging (fix)")):
        a.imshow(im, cmap="gray", vmin=60, vmax=150)
        a.set_title(title, fontsize=10, color=TEXT, loc="left")
        a.axis("off")
    fig.text(0.01, -0.03, "Synthetic test image: 3-pixel cracks on rough asphalt in a 3,072 × 4,080 photo, shrunk 6.4× "
             "to the model's 640-pixel input. Panels 2 and 3 show the same area enlarged: bilinear keeps only some crack "
             "pixels, so the cracks break into dashes; area averaging keeps them continuous.", fontsize=8, color=MUTED, wrap=True)
    fig.savefig(out / "fig_resize_aliasing.png")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    out = cfg.root / "docs" / "presentation" / "subjects" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ds = cfg.path("data_processed") / "rdd_combined_v1"
    codes = [c.code for c in cfg.classes]
    names = {c.code: c.name for c in cfg.classes}
    svm = sorted((cfg.path("models") / "hog_svm").glob("rdd_combined_v1_*"))[-1]
    import json
    hp = json.loads((svm / "metrics.json").read_text(encoding="utf-8"))["patch_summary"]["settings"]["hog"]
    fig_hog(ds, hp, out)
    fig_patches(ds, codes, names, out)
    fig_resize(out)
    print("Saved", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
