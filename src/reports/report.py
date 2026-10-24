"""Inspection reports: self-contained HTML (printable to PDF from a browser) and CSV."""

from __future__ import annotations

import base64
import csv
import html
import io
from datetime import datetime
from pathlib import Path

from src.database.repository import InspectionRecord
from src.inspection.limitations import DISCLAIMER, LIMITATIONS

PROJECT_TITLE = "Intelligent Road Inspection and Damage Assessment"


def _img_tag(path: str | None, alt: str) -> str:
    if not path or not Path(path).is_file():
        return f"<p class='missing'>{html.escape(alt)}: image file not available.</p>"
    p = Path(path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"<figure><img src='data:{mime};base64,{data}' alt='{html.escape(alt)}'><figcaption>{html.escape(alt)}</figcaption></figure>"


def html_report(rec: InspectionRecord, class_codes: list[str], class_names: dict[str, str],
                generated: datetime | None = None) -> str:
    """Return a complete, self-contained HTML document for one inspection."""
    e = html.escape
    generated = generated or datetime.now()
    counts = rec.counts()
    count_rows = "".join(
        f"<tr><td>{e(c)}</td><td>{e(class_names.get(c, c))}</td><td>{counts.get(c, 0)}</td></tr>" for c in class_codes)
    if rec.detections:
        det_rows = "".join(
            f"<tr><td>{i}</td><td>{e(d.class_code)}</td><td>{e(d.class_name)}</td><td>{d.confidence:.2f}</td>"
            f"<td>{d.x1:.0f}, {d.y1:.0f}, {d.x2:.0f}, {d.y2:.0f}</td><td>{d.x2 - d.x1:.0f} × {d.y2 - d.y1:.0f}</td></tr>"
            for i, d in enumerate(rec.detections, 1))
        det_table = ("<table><tr><th>#</th><th>Code</th><th>Category</th><th>Confidence</th>"
                     "<th>Box (x1, y1, x2, y2) px</th><th>Box size px</th></tr>" + det_rows + "</table>")
    else:
        det_table = ("<p><b>No damage was detected at the selected confidence threshold.</b> "
                     "This does not prove the road is undamaged.</p>")
    lims = "".join(f"<li><b>{e(t)}:</b> {e(x)}</li>" for t, x in LIMITATIONS)

    meta = [
        ("Inspection ID", rec.id), ("Inspection date", rec.created_at),
        ("Location", rec.location or "Not recorded"), ("Road age", "Unknown (no verified record)"),
        ("Original file", rec.original_filename or "—"),
        ("Image size", f"{rec.image_width} × {rec.image_height} px"),
        ("Image SHA-256", rec.image_sha256[:16] + "…"),
        ("Model version", rec.model_version), ("Device", rec.device),
        ("Confidence threshold", f"{rec.confidence_threshold:.2f}"), ("IoU threshold", f"{rec.iou_threshold:.2f}"),
        ("Inference time", f"{rec.inference_ms:.0f} ms" if rec.inference_ms is not None else "—"),
        ("Total detections", rec.detection_count),
    ]
    meta_rows = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in meta)
    notes = e(rec.notes) if rec.notes else "<i>None entered.</i>"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Road inspection report #{rec.id}</title>
<style>
 body {{ font-family: Segoe UI, Arial, sans-serif; color:#1b1b1b; max-width: 960px; margin: 24px auto; padding: 0 16px; }}
 h1 {{ font-size: 1.5rem; margin-bottom: 0; }} h2 {{ font-size: 1.15rem; border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 28px; }}
 .sub {{ color:#555; margin-top: 4px; }}
 .warn {{ background:#fff4e5; border-left: 4px solid #e08a00; padding: 10px 14px; margin: 16px 0; }}
 table {{ border-collapse: collapse; width: 100%; margin: 8px 0; font-size: .92rem; }}
 th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; }} th {{ background:#f3f5f7; width: 30%; }}
 .imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
 figure {{ margin: 0; }} img {{ width: 100%; height: auto; border: 1px solid #ddd; }}
 figcaption {{ font-size: .85rem; color:#555; }} .missing {{ color:#a00; }}
 footer {{ margin-top: 32px; font-size: .8rem; color:#666; }}
 @media (max-width: 640px) {{ .imgs {{ grid-template-columns: 1fr; }} }}
 @media print {{ .warn {{ break-inside: avoid; }} }}
</style></head><body>
<h1>Road inspection report #{rec.id}</h1>
<p class="sub">{e(PROJECT_TITLE)} · generated {generated:%Y-%m-%d %H:%M}</p>
<div class="warn"><b>Important:</b> {e(DISCLAIMER)}</div>
<h2>Inspection details</h2><table>{meta_rows}</table>
<h2>Images</h2><div class="imgs">{_img_tag(rec.image_path, "Original image")}{_img_tag(rec.annotated_path, "Model detections")}</div>
<h2>Detected categories (AI output)</h2>
<table><tr><th>Code</th><th>Category</th><th>Count</th></tr>{count_rows}</table>
<h2>Individual detections (AI output)</h2>{det_table}
<p class="sub">Box sizes are in image pixels and do not give real-world dimensions.</p>
<h2>Observations (entered by user)</h2><p>{notes}</p>
<h2>Limitations</h2><ul>{lims}</ul>
<footer>Model trained on RDD2022 (Arya et al., 2022; CC BY 4.0, DOI 10.6084/m9.figshare.21431547.v1).
Detector: Ultralytics YOLO (AGPL-3.0). DSCS-453 project, The Islamia University of Bahawalpur.</footer>
</body></html>"""


def detections_csv(records: list[InspectionRecord]) -> str:
    """One row per detection (inspections without detections get one row with empty detection fields)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["inspection_id", "created_at", "location", "model_version", "confidence_threshold",
                "class_code", "class_name", "confidence", "x1", "y1", "x2", "y2"])
    for r in records:
        base = [r.id, r.created_at, r.location or "", r.model_version, r.confidence_threshold]
        if not r.detections:
            w.writerow(base + [""] * 7)
        for d in r.detections:
            w.writerow(base + [d.class_code, d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2])
    return buf.getvalue()
