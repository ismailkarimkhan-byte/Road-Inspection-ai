"""Run preset image-processing pipelines on a road photo and save comparison sheets.

Usage:
    .venv\\Scripts\\python.exe scripts\\processing_demo.py --image path\\to\\road.jpg
    .venv\\Scripts\\python.exe scripts\\processing_demo.py --image road.jpg --preset crack_edges
Outputs go to outputs/processing/<image-stem>_<preset>.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.processing.image_io import load_image  # noqa: E402
from src.processing.pipeline import Step, edge_density, run_pipeline, side_by_side  # noqa: E402

PRESETS: dict[str, list[Step]] = {
    # Contrast + denoise + edges: shows how crack borders emerge.
    "crack_edges": [Step("grayscale", {}), Step("clahe", {"clip_limit": 2.0}),
                    Step("gaussian_blur", {"kernel_size": 5}), Step("canny", {"low": 50, "high": 150})],
    # Dark-region segmentation cleaned up by morphology: potholes / dark cracks.
    # block_size must exceed the damage size: at 51 px a ~80 px pothole came out
    # as a hollow ring (its interior is "locally average"); 101 px filled it.
    "dark_regions": [Step("grayscale", {}), Step("median_blur", {"kernel_size": 5}),
                     Step("threshold", {"method": "adaptive", "block_size": 101, "c": 10}),
                     Step("opening", {"kernel_size": 3}), Step("closing", {"kernel_size": 7})],
    # Same as crack_edges but restricted to the road surface first.
    "roi_edges": [Step("roi", {"y": 0.4, "height": 0.6}), Step("grayscale", {}),
                  Step("clahe", {}), Step("gaussian_blur", {"kernel_size": 5}),
                  Step("canny", {"low": 50, "high": 150}), Step("dilate", {"kernel_size": 3})],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--preset", choices=[*PRESETS, "all"], default="all")
    args = ap.parse_args()

    cfg = load_config()
    lim = cfg.section("images")
    image = load_image(args.image, allowed_extensions=tuple(lim["allowed_extensions"]),
                       max_bytes=int(lim["max_file_mb"] * 1024 * 1024), max_side_px=lim["max_side_px"])
    out_dir = cfg.path("outputs") / "processing"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in PRESETS if args.preset == "all" else [args.preset]:
        results = run_pipeline(image, PRESETS[name])
        sheet = side_by_side([image] + [r.image for r in results],
                             ["Original"] + [r.title for r in results], height=300)
        out = out_dir / f"{Path(args.image).stem}_{name}.jpg"
        cv2.imencode(".jpg", sheet)[1].tofile(str(out))
        print(f"{name:13s} white-pixel fraction of final step: {edge_density(results[-1].image):.3f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
