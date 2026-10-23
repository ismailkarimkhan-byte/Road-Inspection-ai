"""Count annotation classes of RDD2022 countries without downloading their images.

Usage:
    .venv\\Scripts\\python.exe scripts\\scan_remote_classes.py Czech United_States --sample 0
    .venv\\Scripts\\python.exe scripts\\scan_remote_classes.py Japan --sample 1500
(--sample 0 reads every XML; otherwise a seeded random sample, clearly marked as an estimate.)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data.remote_scan import inner_entries, iter_xmls  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("countries", nargs="+")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    cache = cfg.path("data_raw") / "RDD2022" / "remote_index"
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for country in args.countries:
        t0 = time.time()
        member = f"RDD2022/{country}.zip"
        _, entries = inner_entries(member, cache)
        total_xml = sum(1 for e in entries if e.filename.endswith(".xml") and "/annotations/" in e.filename)
        boxes, images_with = Counter(), Counter()
        n = empty = 0
        for _, data in iter_xmls(member, cache, sample=args.sample or None):
            root = ET.fromstring(data)
            names = [(o.findtext("name") or "").strip() for o in root.iter("object")]
            boxes.update(names)
            images_with.update(set(names))
            empty += not names
            n += 1
        results[country] = {
            "xml_files_in_archive": total_xml,
            "xml_files_read": n,
            "is_estimate": n < total_xml,
            "images_without_boxes": empty,
            "boxes_per_label": dict(boxes.most_common()),
            "images_containing_label": dict(images_with.most_common()),
            "seconds": round(time.time() - t0),
        }
        print(country, json.dumps(results[country], indent=2), flush=True)
    out = cfg.path("outputs") / "dataset_inspection" / f"remote_scan_{'_'.join(args.countries)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
