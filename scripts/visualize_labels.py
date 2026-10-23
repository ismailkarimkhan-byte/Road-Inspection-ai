"""Draw converted YOLO labels on random dataset images for a visual sanity check.

Usage:
    .venv\\Scripts\\python.exe scripts\\visualize_labels.py --name rdd_india_v1 --n 12
Writes a contact sheet to outputs/label_checks/<name>_<split>.jpg
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402

COLORS = [(0, 200, 255), (255, 120, 0), (0, 0, 255), (200, 0, 200)]  # BGR per class


def draw(image: np.ndarray, label_text: str, names: list[str]) -> np.ndarray:
    h, w = image.shape[:2]
    for line in label_text.splitlines():
        cls, cx, cy, bw, bh = line.split()
        c = int(cls)
        x1, y1 = int((float(cx) - float(bw) / 2) * w), int((float(cy) - float(bh) / 2) * h)
        x2, y2 = int((float(cx) + float(bw) / 2) * w), int((float(cy) + float(bh) / 2) * h)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[c % 4], 3)
        cv2.putText(image, names[c], (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[c % 4], 2)
    return image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    names = [c.code for c in cfg.classes]
    root = cfg.path("data_processed") / args.name
    labels = sorted((root / "labels" / args.split).glob("*.txt"))
    labelled = [p for p in labels if p.read_text(encoding="utf-8").strip()]
    picks = random.Random(args.seed).sample(labelled, min(args.n, len(labelled)))

    tiles = []
    for lp in picks:
        img_path = next((root / "images" / args.split).glob(lp.stem + ".*"))
        img = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        img = draw(img, lp.read_text(encoding="utf-8"), names)
        img = cv2.resize(img, (480, 480))
        cv2.putText(img, lp.stem, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    out = cfg.path("outputs") / "label_checks" / f"{args.name}_{args.split}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet)[1].tofile(str(out))
    print(f"Wrote {out} ({len(picks)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
