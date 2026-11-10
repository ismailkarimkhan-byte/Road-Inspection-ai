"""Draw damage boxes on the local photos (simple desktop tool; nothing leaves this computer).

Usage:
    .venv\\Scripts\\python.exe scripts\\label_photos.py
Keys:
    1 / 2 / 3 / 4   choose the class: D00 longitudinal, D10 transverse, D20 alligator, D40 pothole
    drag            draw a box with the chosen class
    right-click     delete the box under the pointer
    Z               undo the last box
    → or N          save and go to the next photo      ← or P   save and go back
    Esc             save and quit
A photo counts as reviewed once it has been saved, even with no boxes (= no damage).
Labels go to data/local_pakistan/new_photos/labels/<photo>.txt. No model suggestions are shown, so the
labels are not influenced by the model that will be tested on them.
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageOps, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.data.local_labels import load_labels, save_labels  # noqa: E402
from src.evaluation.matching import Box  # noqa: E402

COLORS = ["#ffb000", "#00a0ff", "#ff2050", "#c000ff"]
HELP = {
    "D00": "Longitudinal crack: a crack running ALONG the road",
    "D10": "Transverse crack: a crack running ACROSS the road",
    "D20": "Alligator crack: a network of connected cracks (one box around the area)",
    "D40": "Pothole: a hole where the surface is missing",
}


class Labeller:
    def __init__(self, root: tk.Tk, photos: list[Path], labels_dir: Path, codes: list[str], max_h: int):
        self.root, self.photos, self.labels_dir, self.codes = root, photos, labels_dir, codes
        self.max_h, self.index, self.cls = max_h, 0, 0
        self.boxes: list[Box] = []
        self.drag = None
        self.status = tk.Label(root, anchor="w", font=("Segoe UI", 10))
        self.status.pack(fill="x")
        self.canvas = tk.Canvas(root, cursor="crosshair", highlightthickness=0)
        self.canvas.pack()
        self.keys = tk.Label(root, anchor="w", justify="left", font=("Segoe UI", 9),
                             text="   ".join(f"{i + 1} = {c}" for i, c in enumerate(codes))
                             + "  ·  drag = box · right-click = delete · Z = undo · → next · ← back · Esc = save and quit")
        self.keys.pack(fill="x")
        for i in range(len(codes)):
            root.bind(str(i + 1), lambda e, i=i: self.set_class(i))
        root.bind("<Right>", lambda e: self.move(1))
        root.bind("n", lambda e: self.move(1))
        root.bind("<Left>", lambda e: self.move(-1))
        root.bind("p", lambda e: self.move(-1))
        root.bind("z", lambda e: self.undo())
        root.bind("<Escape>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.canvas.bind("<ButtonPress-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<Button-3>", self.delete_at)
        self.first_unreviewed()
        self.load()

    # ------------------------------------------------------------------ photo handling
    def label_path(self, photo: Path) -> Path:
        return self.labels_dir / f"{photo.stem}.txt"

    def first_unreviewed(self) -> None:
        self.index = next((i for i, p in enumerate(self.photos) if not self.label_path(p).is_file()), 0)

    def load(self) -> None:
        photo = self.photos[self.index]
        with Image.open(photo) as im:
            self.image = ImageOps.exif_transpose(im).convert("RGB")
        self.w, self.h = self.image.size
        self.scale = self.max_h / self.h
        shown = self.image.resize((round(self.w * self.scale), self.max_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(shown)
        self.canvas.config(width=shown.width, height=shown.height)
        self.status.config(wraplength=shown.width - 10, justify="left")
        self.keys.config(wraplength=shown.width - 10)
        self.boxes = load_labels(self.label_path(photo), self.w, self.h) or []
        self.redraw()

    def save(self) -> None:
        save_labels(self.label_path(self.photos[self.index]), self.boxes, self.w, self.h)

    def move(self, step: int) -> None:
        self.save()
        self.index = min(max(self.index + step, 0), len(self.photos) - 1)
        self.load()

    def quit(self) -> None:
        self.save()
        self.root.destroy()

    # ------------------------------------------------------------------ drawing
    def set_class(self, i: int) -> None:
        self.cls = i
        self.redraw()

    def start(self, e) -> None:
        self.drag = (e.x, e.y)

    def motion(self, e) -> None:
        if self.drag:
            self.redraw(preview=(*self.drag, e.x, e.y))

    def finish(self, e) -> None:
        if not self.drag:
            return
        x1, y1 = self.drag
        self.drag = None
        s = self.scale
        box = Box(self.cls, min(x1, e.x) / s, min(y1, e.y) / s, max(x1, e.x) / s, max(y1, e.y) / s)
        if box.x2 - box.x1 >= 8 and box.y2 - box.y1 >= 8:
            self.boxes.append(box)
        self.redraw()

    def delete_at(self, e) -> None:
        x, y = e.x / self.scale, e.y / self.scale
        hits = [b for b in self.boxes if b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2]
        if hits:
            self.boxes.remove(min(hits, key=lambda b: (b.x2 - b.x1) * (b.y2 - b.y1)))  # smallest = innermost
        self.redraw()

    def undo(self) -> None:
        if self.boxes:
            self.boxes.pop()
        self.redraw()

    def redraw(self, preview=None) -> None:
        c, s = self.canvas, self.scale
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self.tk_image)
        for b in self.boxes:
            col = COLORS[b.cls]
            c.create_rectangle(b.x1 * s, b.y1 * s, b.x2 * s, b.y2 * s, outline=col, width=3)
            c.create_text(b.x1 * s + 4, b.y1 * s + 2, anchor="nw", text=self.codes[b.cls], fill=col,
                          font=("Segoe UI", 11, "bold"))
        if preview:
            c.create_rectangle(*preview, outline=COLORS[self.cls], width=2, dash=(6, 4))
        done = sum(self.label_path(p).is_file() for p in self.photos)
        photo = self.photos[self.index]
        self.status.config(
            text=f"Photo {self.index + 1} of {len(self.photos)} · {photo.parent.name}/{photo.name} · "
                 f"{len(self.boxes)} box(es) · reviewed {done}/{len(self.photos)}\n"
                 f"Drawing: {self.codes[self.cls]} = {HELP[self.codes[self.cls]]}",
            fg=COLORS[self.cls])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=r"data\local_pakistan\new_photos")
    ap.add_argument("--labels", help="label folder (default: <folder>/labels)")
    ap.add_argument("--max-height", type=int, default=None, help="display height in pixels")
    args = ap.parse_args()
    cfg = load_config()
    folder = cfg.root / args.folder
    photos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                    and "labels" not in p.parts)
    if not photos:
        raise SystemExit(f"No photos found in {folder}")
    root = tk.Tk()
    root.title("Road damage labelling")
    max_h = args.max_height or root.winfo_screenheight() - 190   # room for the title bar and the two text rows
    Labeller(root, photos, Path(args.labels) if args.labels else folder / "labels", [c.code for c in cfg.classes], max_h)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
