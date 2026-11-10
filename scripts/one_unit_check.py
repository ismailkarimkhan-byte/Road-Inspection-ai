"""Run the deployed model on the One Unit photos (D-019) and score it against the student's folders.

Usage:  .venv\\Scripts\\python.exe scripts\\one_unit_check.py
The student sorted each photo into cracked/ or sound/ before the model saw it, so the folder is used as a
photo-level answer. Writes docs/report/data/one_unit_check.json (no images, no metadata) and annotated
copies (without EXIF/GPS) to outputs/one_unit_check/.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.analyse_local_photos import load_upright_bgr  # noqa: E402
from src.config import load_config  # noqa: E402
from src.detection.inference import YoloDetector, draw_detections  # noqa: E402


def main() -> int:
    cfg = load_config()
    d = cfg.section("detection")
    names = {c.code: c.name for c in cfg.classes}
    det = YoloDetector(cfg.root / d["weights"], names, imgsz=d["imgsz"], device_preference="auto")
    det.warmup()
    folder = cfg.root / "data" / "local_pakistan" / "new_photos"
    out = cfg.path("outputs") / "one_unit_check"
    out.mkdir(parents=True, exist_ok=True)
    conf = d["confidence_threshold"]

    photos = []
    for p in sorted(folder.glob("*/*.jpg"), key=lambda p: p.name):
        image = load_upright_bgr(p)
        res = det.predict(image, conf=0.10, iou=d["iou_threshold"])
        dets = sorted(res.detections, key=lambda x: -x.confidence)
        at_conf = [x for x in dets if x.confidence >= conf]
        photos.append({"file": p.name, "folder": p.parent.name,
                       "boxes_at_app_conf": [f"{x.class_code} {x.confidence:.2f}" for x in at_conf],
                       "boxes_0.10_to_app_conf": [f"{x.class_code} {x.confidence:.2f}" for x in dets if x.confidence < conf]})
        vis = draw_detections(image, at_conf)
        s = 900 / max(vis.shape[:2])
        vis = cv2.resize(vis, (round(vis.shape[1] * s), round(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out / p.name))
        print(f"{p.parent.name:7s} {p.stem[-9:]}  at {conf}: {photos[-1]['boxes_at_app_conf']}  "
              f"(0.10–{conf}: {photos[-1]['boxes_0.10_to_app_conf']})", flush=True)

    def share(folder_name: str) -> tuple[int, int]:
        rows = [r for r in photos if r["folder"] == folder_name]
        return sum(bool(r["boxes_at_app_conf"]) for r in rows), len(rows)

    flagged, n_cracked = share("cracked")
    alarms, n_sound = share("sound")
    summary = {"model": det.info.version, "device": det.info.device, "confidence_threshold": conf,
               "measured": datetime.now().isoformat(timespec="seconds"),
               "note": ("One Unit, Bahawalpur, 10 Nov 2026, 26 student photos (D-019). Answer = the student's folder, "
                        "chosen before the model saw the photos. Photo-level only; no box labels yet."),
               "cracked_photos_flagged": [flagged, n_cracked], "sound_photos_with_a_box": [alarms, n_sound],
               "photos": photos}
    (cfg.root / "docs" / "report" / "data" / "one_unit_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCracked photos flagged: {flagged}/{n_cracked}   Sound photos with a box: {alarms}/{n_sound}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
