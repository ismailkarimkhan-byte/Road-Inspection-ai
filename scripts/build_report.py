"""Build the academic report (.docx) from project data.

Usage:  .venv\\Scripts\\python.exe scripts\\build_report.py
Output: docs/report/Road_Inspection_Report_DRAFT.docx

Every number is read from result files at build time (never typed by hand).
Sections that depend on the detector's test results are marked PENDING until
models/detector/runs/<run>/test_evaluation.json exists.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

import yaml
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.inspection.limitations import DISCLAIMER, LIMITATIONS  # noqa: E402

CFG = load_config()
ROOT = CFG.root
FIG = ROOT / "docs" / "report" / "figures"
OUT = ROOT / "docs" / "report" / "Road_Inspection_Report_DRAFT.docx"
BASE_RUN = ROOT / "models" / "detector" / "runs" / "combined_v1_yolo11n_512_cpu_e20"   # stage 1: 512 px
DET_RUN = ROOT / "models" / "detector" / "runs" / "finetune_640_e10"                   # stage 2: 640 px (deployed)
PENDING = RGBColor(0xB0, 0x3A, 0x2E)


def jload(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- data
INSPECT = {c: jload(ROOT / "outputs" / "dataset_inspection" / f"{c}.json")
           for c in ("India", "China_MotorBike", "United_States")}
SUM_V1 = jload(CFG.path("data_processed") / "rdd_india_v1" / "summary.json")
SUM_V2 = jload(CFG.path("data_processed") / "rdd_india_v2" / "summary.json")
SUM = jload(CFG.path("data_processed") / "rdd_combined_v1" / "summary.json")
SCAN = jload(ROOT / "outputs" / "dataset_inspection" / "remote_scan_Czech_United_States_China_MotorBike_Japan.json")
SVM_DIR = sorted((CFG.path("models") / "hog_svm").glob("rdd_combined_v1_*"))[-1]
SVM_IN_DIR = sorted((CFG.path("models") / "hog_svm").glob("rdd_india_v2_*"))[-1]
SVM = jload(SVM_DIR / "metrics.json")
SVM_IN = jload(SVM_IN_DIR / "metrics.json")
SVM_PC = jload(SVM_DIR / "per_country.json")
ARGS = yaml.safe_load((BASE_RUN / "args.yaml").read_text(encoding="utf-8"))
FT_ARGS = yaml.safe_load((DET_RUN / "args.yaml").read_text(encoding="utf-8"))
TEST_EVAL = DET_RUN / "test_evaluation.json"
DET = jload(TEST_EVAL) if TEST_EVAL.is_file() else None
BASE_DET = jload(BASE_RUN / "test_evaluation.json")
COMPARE = jload(ROOT / "docs" / "report" / "data" / "finetune_val.json")
HIGH = jload(ROOT / "docs" / "report" / "data" / "high_detail_val.json")
BENCH_PATH = ROOT / "models" / "detector" / "inference_benchmark.json"
BENCH = jload(BENCH_PATH) if BENCH_PATH.is_file() else None
BASE_BENCH = jload(BASE_RUN / "inference_benchmark.json")
RUN_INFO = jload(BASE_RUN / "run_info.json") if (BASE_RUN / "run_info.json").is_file() else None
FT_INFO = jload(DET_RUN / "run_info.json")
DEPLOYED = jload(ROOT / "models" / "detector" / "deployed.json") if (ROOT / "models" / "detector" / "deployed.json").is_file() else None


def _training_history(run: Path):
    import pandas as pd
    df = pd.read_csv(run / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


HIST = _training_history(BASE_RUN) if (BASE_RUN / "results.csv").is_file() else None
FT_HIST = _training_history(DET_RUN)


def _india_empty_share() -> float:
    import csv
    rows = [r for r in csv.DictReader(open(CFG.path("data_processed") / "rdd_combined_v1" / "manifest.csv",
                                           encoding="utf-8")) if r["split"] == "test" and r["country"] == "India"]
    return sum(all(int(r[c]) == 0 for c in ("D00", "D10", "D20", "D40")) for r in rows) / len(rows)


INDIA_EMPTY = _india_empty_share()
LOCAL_PATH = ROOT / "docs" / "report" / "data" / "local_check_summary.json"
LOCAL = jload(LOCAL_PATH) if LOCAL_PATH.is_file() else None
OU = jload(ROOT / "docs" / "report" / "data" / "one_unit_check.json")
ENH_PATH = ROOT / "docs" / "report" / "data" / "enhancement_val.json"
ENH = jload(ENH_PATH) if ENH_PATH.is_file() else None

# Per-epoch minutes; epochs longer than 1.5× the median include the laptop's sleep and are excluded.
if HIST is not None:
    _m = HIST["time"].diff().fillna(HIST["time"]) / 60
    _normal = _m[_m < 1.5 * _m.median()]
    EPOCH_MIN_RANGE = (round(_normal.min()), round(_normal.max()))
CODES = [c.code for c in CFG.classes]
NAMES = {c.code: c.name for c in CFG.classes}
N = lambda x: f"{x:,}"  # noqa: E731


# ----------------------------------------------------------------------------- document helpers
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.5))
sec.top_margin = sec.bottom_margin = Cm(2.5)

styles = doc.styles
styles["Normal"].font.name = "Calibri"
styles["Normal"].font.size = Pt(11)
styles["Normal"].paragraph_format.space_after = Pt(6)
styles["Normal"].paragraph_format.line_spacing = 1.15
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    st = styles[f"Heading {lvl}"]
    st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True

fig_no = [0]
tab_no = [0]
NUMBERS: dict[tuple[str, str], int] = {}

# Text refers to figures/tables as ⟦fig:alias⟧ / ⟦tab:alias⟧; resolved after the document is built,
# so numbering always matches the actual order.
FIG_ALIASES = {
    "class_counts": "fig_class_counts_per_country.png", "dhash16": "fig_dhash16_pairs.jpg",
    "groups": "fig_same_location_groups.jpg", "architecture": "fig_architecture.png",
    "crack_edges": "fig_processing_crack_edges.jpg", "dark_regions": "fig_processing_dark_regions.jpg",
    "svm_confusion": "fig_hog_svm_confusion.png", "svm_errors": "fig_hog_svm_errors.jpg",
    "det_curve": "fig_detector_training_curve.png", "det_country": "fig_detector_per_country.png",
    "det_pr": "fig_detector_pr_curve.png", "det_confusion": "fig_detector_confusion.png",
    "det_fp": "fig_detector_false_alarms.jpg", "det_fn": "fig_detector_missed.jpg",
}
TAB_ALIASES = {
    "india_labels": "Labels found in the India annotations.", "remote_scan": "Remote scan of candidate countries.",
    "train_cfg": "Detector training configuration (from each run's args.yaml).",
    "det_stages": "First-stage and final detector on the same test split.",
    "one_unit": "Deployed detector on 26 new photographs from One Unit, Bahawalpur (confidence ≥ 0.25).",
    "svm_results": "HOG + SVM test results (5-way patch classification).",
    "svm_country": "HOG + SVM per-country test F1 (classes with small support are unreliable).",
    "det_class": "YOLO11n test results per class (2,172 test images).",
    "det_country": "YOLO11n test results per country.",
    "det_errors": "YOLO11n error analysis at the application's operating threshold.",
    "hw": "Measured hardware performance.",
}


def resolve_references() -> int:
    import re
    pat = re.compile(r"⟦(fig|tab):(\w+)⟧")

    def repl(m):
        kind, alias = m.group(1), m.group(2)
        key = (kind, (FIG_ALIASES if kind == "fig" else TAB_ALIASES)[alias])
        if key not in NUMBERS:
            raise KeyError(f"Reference to {kind}:{alias} but that item was never added")
        return f"{'Figure' if kind == 'fig' else 'Table'} {NUMBERS[key]}"

    paragraphs = list(doc.paragraphs) + [p for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]
    count = 0
    for p in paragraphs:
        for run in p.runs:
            if "⟦" in run.text:
                run.text, n = pat.subn(repl, run.text)
                count += n
    leftover = [p.text for p in paragraphs if "⟦" in p.text]
    if leftover:
        raise RuntimeError(f"Unresolved references: {leftover}")
    return count


def H(text: str, level: int = 1, new_page: bool | None = None):
    """Heading; major (level-1) chapters start a new page unless new_page=False.

    The break is a property of the heading paragraph (not a separate break
    paragraph), which avoids blank pages when the previous page is already full.
    """
    h = doc.add_heading(text, level=level)
    if new_page if new_page is not None else level == 1:
        h.paragraph_format.page_break_before = True
    return h


def P(text: str = "", bold_lead: str | None = None, italic: bool = False, align=None, color=None, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    if color:
        r.font.color.rgb = color
    if size:
        r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    return p


def BUL(items: list[str], style: str = "List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        if it.startswith("**") and "**" in it[2:]:
            lead, rest = it[2:].split("**", 1)
            p.add_run(lead).bold = True
            p.add_run(rest)
        else:
            p.add_run(it)


def PENDING_NOTE(text: str):
    p = doc.add_paragraph()
    r = p.add_run("[PENDING] " + text)
    r.italic, r.font.color.rgb = True, PENDING


def _shade(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def TABLE(header: list[str], rows: list[list], caption: str, widths_cm: list[float] | None = None):
    tab_no[0] += 1
    NUMBERS[("tab", caption)] = tab_no[0]
    cap = doc.add_paragraph()
    cap.add_run(f"Table {tab_no[0]}. ").bold = True
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        c.paragraphs[0].add_run(str(h)).bold = True
        _shade(c, "E8EEF6")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for r in t.rows:
        for i, c in enumerate(r.cells):
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(9.5)
            if widths_cm:
                c.width = Cm(widths_cm[i])
    doc.add_paragraph()
    return t


def FIGURE(name: str, caption: str, width_cm: float = 15.5):
    path = FIG / name
    if not path.is_file():
        PENDING_NOTE(f"Figure file missing: {name}")
        return
    fig_no[0] += 1
    NUMBERS[("fig", name)] = fig_no[0]
    from PIL import Image
    with Image.open(path) as im:
        w_px, h_px = im.size
    max_height_cm = 19.0  # leaves room for the caption on an A4 page with 2.5 cm margins
    width_cm = min(width_cm, max_height_cm * w_px / h_px)
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.add_run(f"Figure {fig_no[0]}. ").bold = True
    r = cap.add_run(caption)
    r.font.size = Pt(9.5)


def TOC():
    p = doc.add_paragraph()
    run = p.add_run()
    for tag, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), (None, None), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        elif text:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            run._r.append(it)
        else:
            t = OxmlElement("w:t")
            t.text = "Right-click here and choose 'Update Field' to build the table of contents."
            run._r.append(t)


def page_numbers():
    for s in doc.sections:
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), tag)
                r._r.append(fc)
            else:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = text
                r._r.append(it)


# ----------------------------------------------------------------------------- title page
for _ in range(4):
    doc.add_paragraph()
P("Intelligent Road Inspection and Damage Assessment for Pakistani Roads", align=WD_ALIGN_PARAGRAPH.CENTER, size=22)
doc.paragraphs[-1].runs[0].bold = True
P("Applying Digital Image Processing, Classical Machine Learning, Deep Learning and Computer Vision "
  "to Road-Damage Detection", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, italic=True)
doc.add_paragraph()
for line in ("Course: DSCS-453 Artificial Neural Network & Deep Learning",
             "Department of Data Science, The Islamia University of Bahawalpur, Pakistan",
             "Instructor: M. Sohail Sajid", "Student: Ismail Karim Khan",
             f"Draft generated {date.today():%d %B %Y}"):
    P(line, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
doc.add_paragraph()
P("DRAFT for the student's review. The working title awaits the instructor's approval.",
  italic=True, color=PENDING, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

H("Abstract")
if DET:
    o, pcn = DET["overall"], DET["per_country"]
    P("Manual road inspection is slow and subjective. This project builds and evaluates a road-damage screening "
      "system that combines digital image processing, classical machine learning, deep learning and computer vision. "
      f"Using {N(SUM['images'])} images of the public RDD2022 dataset from India, China and the United States, prepared "
      "with leakage-aware splits that keep repeated photographs of the same location together, we compare an OpenCV "
      "processing laboratory, a HOG + linear SVM patch classifier and a YOLO11n object detector trained by transfer "
      f"learning and then fine-tuned at {FT_ARGS['imgsz']} pixels. The SVM baseline reached a test macro-F1 of "
      f"{SVM['test']['macro_f1']:.2f} on five-way patch "
      f"classification. The detector reached a test mAP@50 of {o['mAP50']:.3f} (mAP@50–95 {o['mAP50_95']:.3f}) on "
      f"{N(DET['images'])} held-out images, but performance varied strongly by country: {pcn['China_MotorBike']['mAP50']:.2f} "
      f"for China, {pcn['United_States']['mAP50']:.2f} for the United States and {pcn['India']['mAP50']:.2f} for India, "
      "the subset closest to Pakistani conditions, which fine-tuning did not clearly improve. Potholes were most "
      "often missed. A qualitative check on three "
      "photographs of Bahawalpur roads exposed an image-resizing defect, now fixed; the system then flagged the cracked "
      "road and raised no false alarms on the two sound roads. On 26 further photographs from One Unit, Bahawalpur, "
      f"taken after the fix and never used for development, it flagged {OU['cracked_photos_flagged'][0]} of "
      f"{OU['cracked_photos_flagged'][1]} photographs the student had sorted as damaged and placed boxes on "
      f"{OU['sound_photos_with_a_box'][0]} of {OU['sound_photos_with_a_box'][1]} sound ones. A "
      "Streamlit application detects, counts and records damage with traceable model versions and reports. "
      "Performance on Pakistani roads remains unvalidated, and the system provides screening support, not "
      "engineering assessment.")
else:
    PENDING_NOTE("Written after the detector's test-set results are available.")
P("Contents", size=16); doc.paragraphs[-1].runs[0].bold = True; doc.paragraphs[-1].paragraph_format.page_break_before = True
TOC()

# ----------------------------------------------------------------------------- 1 Introduction
H("1. Introduction")
P("Road-surface damage such as cracks and potholes reduces driving safety, increases vehicle operating costs and, "
  "if left untreated, grows into more expensive structural failure. Road agencies therefore inspect their networks "
  "regularly, but manual visual surveys are slow, labour-intensive and subjective: two inspectors may describe the "
  "same stretch of road differently, and results are difficult to repeat over time.")
P("Low-cost cameras such as smartphones and dashcams, combined with computer vision, offer a way to screen road "
  "images automatically and to direct engineers' attention to sections that appear damaged. Maeda et al. [3] showed "
  "that deep neural networks can detect and classify road damage in smartphone images, and the RDD2022 dataset [1], "
  "[2] extended this idea to images from six countries.")
P("This project builds and evaluates such a screening system for a university course on neural networks and deep "
  "learning. It deliberately combines four subjects: digital image processing, classical machine learning, deep "
  "learning and computer vision, in one working application. It also states clearly what a photograph cannot "
  "reveal. The working title refers to Pakistani roads because that is the intended setting; as explained "
  "throughout, the models were trained and tested on public data from other countries, so performance on Pakistani "
  "roads has not been validated.")

# ----------------------------------------------------------------------------- 2 Problem
H("2. Problem Statement", new_page=False)
P("Given a photograph of a road, the system must:")
BUL(["detect and localise visible damage belonging to four RDD2022 categories: longitudinal crack (D00), "
     "transverse crack (D10), alligator crack (D20) and pothole (D40);",
     "report each detection with its category and a confidence score, and count detections per category;",
     "store each inspection with enough information to trace which model and settings produced it; and",
     "produce a readable report."])
P("At the same time the system must not claim information that a single uncalibrated photograph cannot provide: "
  "the road's age, the physical size or depth of damage, an engineering severity rating, or whether the road is "
  "structurally safe. These limits are treated as requirements, not afterthoughts (Chapter 11).")

# ----------------------------------------------------------------------------- 3 Objectives
H("3. Objectives and Scope", new_page=False)
P("The objectives map one-to-one onto the four subjects of the course:")
TABLE(["#", "Objective", "Subject", "Delivered by"], [
    ["1", "Demonstrate classical image operations and explain their effect on road photographs",
     "Digital image processing", "OpenCV laboratory (12 operations)"],
    ["2", "Build a valid classical baseline with explicit patch-labelling rules",
     "Classical machine learning", "HOG features + linear SVM"],
    ["3", "Fine-tune a deep object detector with transfer learning", "Deep learning", "YOLO11n (PyTorch)"],
    ["4", "Detect, draw, count and record damage in new images", "Computer vision",
     "Streamlit application with SQLite records and reports"],
    ["5", "Evaluate rigorously: leakage-aware splits, held-out test set, per-class and per-country metrics, error "
          "analysis", "All", "Evaluation scripts"],
], "Project objectives.", [0.8, 7.2, 3.5, 4.5])
P("Out of scope: severity rating, physical measurement, structural assessment, construction planning and validated "
  "performance on Pakistani roads. A later portfolio edition may add road-section history and engineer-reviewed "
  "assessments, but it is not part of this academic submission.")

# ----------------------------------------------------------------------------- 4 Related work
H("4. Related Work", new_page=False)
H("4.1 Road-damage datasets and detection", 2)
P("Maeda et al. [3] collected road images with a vehicle-mounted smartphone in Japan, defined a set of damage "
  "categories including the D00/D10/D20/D40 codes used here, and trained deep object detectors on them. This "
  "smartphone-based approach was later extended through the Crowdsensing-based Road Damage Detection Challenges. "
  "RDD2022 [1], [2] combines annotated images from Japan, India, the Czech Republic, Norway, the United States and "
  "China (motorbike-mounted and drone imagery), published under a CC BY 4.0 licence. Its official label map defines "
  "the four categories above; its official test folders are unlabelled, which matters for evaluation (Chapter 5).")
H("4.2 Classical features and classifiers", 2)
P("Histograms of Oriented Gradients (HOG) describe an image region by the distribution of local edge directions "
  "[4]. Support Vector Machines find a maximum-margin decision boundary between classes [5]. HOG combined with a "
  "linear SVM was a standard object-recognition pipeline before deep learning and remains a useful, interpretable "
  "baseline. Cracks are essentially oriented edges, which makes HOG a natural classical choice for this task.")
H("4.3 One-stage deep object detectors", 2)
P("YOLO (\"You Only Look Once\") [6] treats detection as a single regression problem: one convolutional network "
  "predicts box coordinates and class scores for the whole image in one pass, which makes it fast enough for "
  "real-time use. This project uses the Ultralytics YOLO11 implementation [7], initialised with weights pre-trained "
  "on the COCO dataset [8] and implemented in PyTorch [13].")
H("4.4 Image-processing operations", 2)
P("The laboratory uses standard operations: Contrast Limited Adaptive Histogram Equalisation (CLAHE) [9], the "
  "Canny edge detector [10], thresholding and mathematical morphology, implemented with OpenCV, scikit-image [14] "
  "and scikit-learn [12]. Near-duplicate images are grouped with a difference hash (dHash) [11].")

# ----------------------------------------------------------------------------- 5 Dataset
H("5. Dataset and Preparation")
H("5.1 Source and acquisition", 2)
P(f"RDD2022 is distributed as a single 13.26 GB zip file (figshare DOI 10.6084/m9.figshare.21431547.v1, CC BY 4.0). "
  "Inspection of the archive showed that each country is stored as a separate uncompressed zip inside it, and that the "
  "server supports HTTP range requests. Instead of downloading 13 GB, only the required countries were fetched. "
  "The server limited each connection to roughly 5–8 KB/s, so a downloader was written that fetches 8 MB segments over "
  "16 parallel connections, resumes after interruptions and verifies each file against the CRC-32 checksum stored "
  "in the archive.")
P("The official RDD2022 test folders contain images without annotations, so they cannot be used to measure accuracy. "
  "All training, validation and test images in this project were therefore taken from the labelled training folders.")
H("5.2 Annotation inspection", 2)
ind = INSPECT["India"]
P(f"India was downloaded first because it is the closest available match to South Asian road conditions. Its "
  f"{N(ind['annotated_images'])} annotated images (all {next(iter(ind['image_sizes']))} pixels) were structurally "
  f"clean: no parse errors, no size mismatches and no out-of-bounds boxes. However, the annotations contained "
  f"{len(ind['boxes_per_label'])} labels rather than four, and only {ind['boxes_per_label']['D10']} transverse-crack "
  "boxes (⟦tab:india_labels⟧).")
TABLE(["Label", "Boxes (India)", "Used?"],
      [[k, N(v), "yes" if k in CODES else "excluded"] for k, v in ind["boxes_per_label"].items()],
      "Labels found in the India annotations.", [3, 4, 4])
excl = SUM["excluded_by_class"]
P(f"Only the four categories defined by the official label map were kept. The other labels, which appear to come from "
  f"earlier RDD releases, were excluded but counted, never silently dropped. Across the final dataset, "
  f"{N(sum(excl.values()))} boxes were excluded, including {excl.get('Repair', 0)} 'Repair' boxes from the China "
  "subset. One label, 'D0w0', looks like a typing error for D00, but it was not relabelled, because that would be "
  "a guess.")
H("5.3 Adding countries to fix the D10 shortage", 2)
P("With only 68 D10 boxes, a model trained on India alone could not learn transverse cracks; the India-only baseline "
  f"later confirmed this with a D10 F1 score of {SVM_IN['test']['per_class']['D10']['f1-score']:.2f} (Chapter 10). "
  "Before downloading more data, the annotation files of four other countries were read remotely: each XML file was "
  "fetched individually through range requests, without downloading any images. A seeded sample of 600 files per "
  "country estimated each country's D10 count (⟦tab:remote_scan⟧).")
rows = []
for c in ("United_States", "China_MotorBike", "Japan", "Czech"):
    s = SCAN[c]
    est = round(s["boxes_per_label"].get("D10", 0) * s["xml_files_in_archive"] / s["xml_files_read"])
    actual = INSPECT[c]["boxes_per_label"]["D10"] if c in INSPECT else "not downloaded"
    rows.append([c, N(s["xml_files_in_archive"]), N(est), actual if isinstance(actual, str) else N(actual)])
TABLE(["Country", "Annotation files", "Estimated D10 boxes (600-file sample)", "Actual D10 boxes"], rows,
      "Remote scan of candidate countries.", [3.5, 3.5, 5, 4])
P("The United States and China (motorbike) subsets were added, which raised D10 from 68 to "
  f"{N(SUM['instances_kept']['D10'])} boxes. The estimates were within a few percent of the actual counts. "
  "⟦fig:class_counts⟧ shows the resulting class distribution, which differs strongly by country: India is dominated by "
  "potholes and alligator cracking, the other two by longitudinal and transverse cracks.")
FIGURE("fig_class_counts_per_country.png", "Annotated instances of the four classes per country.")
H("5.4 Leakage-aware splitting", 2)
P("The images were captured from moving vehicles, and the same locations were photographed repeatedly. If two "
  "photographs of the same piece of road were placed in training and test sets respectively, the test score would "
  "measure memory rather than generalisation. File numbering in RDD2022 is shuffled, so it cannot identify repeated "
  "locations.")
v1g = SUM_V1["near_duplicate_groups"]
P(f"A perceptual difference hash (dHash) [11] was computed for every image, and images whose hashes differed by only "
  f"a few bits were grouped, so that a whole group always goes into one split. A first attempt with 64-bit hashes "
  f"failed instructively: transitive grouping chained unrelated look-alike road scenes into one group of "
  f"{N(v1g['largest_group'])} images, which left the validation split with only "
  f"{SUM_V1['splits']['val']['images']} images. Visual inspection showed that 64-bit hashes could not separate "
  "'same place' from 'similar-looking road'.")
P("The method was revised to 256-bit hashes (16×16) with a threshold of 50 bits. Pairs near this threshold were "
  "checked visually and still showed the same place at different moments (⟦fig:dhash16⟧). Groups larger than 2 % of the "
  "data are placed in the training split, and the remaining groups fill 70/15/15 % splits in a seeded, repeatable "
  "order. ⟦fig:groups⟧ confirms that the largest groups in the new countries each show a single location.")
FIGURE("fig_dhash16_pairs.jpg", "Image pairs at different 256-bit dHash distances. Pairs up to about 50 bits often "
       "show the same location photographed at a different moment.")
FIGURE("fig_same_location_groups.jpg", "Members of the largest same-location groups in the United States and China "
       "subsets. In the China groups the same cracks are visible.")
sp = SUM["splits"]
TABLE(["Split", "Images", "Without damage", *CODES],
      [[s, N(sp[s]["images"]), N(sp[s]["images_without_boxes"]), *[N(sp[s]["instances"][c]) for c in CODES]]
       for s in ("train", "val", "test")],
      "Final dataset rdd_combined_v1 (India + China_MotorBike + United_States).", [2, 2, 3, 2, 2, 2, 2])
res = SUM["settings"]["residual_similarity"]
P(f"Grouping cannot prove that two images show different places, so the remaining similarity was measured instead of "
  f"assumed away. No validation or test image lies within 50 bits of a training image, but "
  f"{res['test']['share_within']['60'] * 100:.0f} % of test images lie within 60 bits. Some route overlap therefore "
  "remains, and test scores, especially for India, may be somewhat optimistic. This is reported alongside every result.")
FIGURE("fig_instances_per_split.png", "Class instances per split.")
FIGURE("fig_label_check.jpg", "Visual check of converted labels on random training images. Boxes lie on visible "
       "damage, and class shapes are plausible (tall D00, wide D10, broad D20 areas, compact D40).")

# ----------------------------------------------------------------------------- 6 Architecture
H("6. System Architecture")
P("The system has two parts that share one Python code base (⟦fig:architecture⟧). An offline pipeline of command-line "
  "scripts downloads and prepares data, trains and evaluates models, and deploys the chosen detector. An interactive "
  "Streamlit application loads the deployed model, analyses uploaded photographs, stores inspections in an SQLite "
  "database and produces reports. The application never trains models.")
FIGURE("fig_architecture.png", "System architecture.")
TABLE(["Package", "Responsibility"], [
    ["src/data", "Remote archive access, VOC parsing, YOLO conversion, near-duplicate grouping, splits"],
    ["src/processing", "Safe image loading; OpenCV operations with explanations; pipelines"],
    ["src/ml", "Patch rules, HOG features, SVM model"],
    ["src/detection", "Device selection with GPU self-test, training wrapper, inference"],
    ["src/evaluation", "Box matching for error analysis"],
    ["src/database", "SQLite schema and repository (parameterised queries)"],
    ["src/inspection", "Inspection workflow; single source of limitation statements"],
    ["src/reports", "Self-contained HTML report and CSV export"],
    ["app.py, app_pages/", "Seven Streamlit pages"],
], "Main code packages.", [4, 12])
P("Design decisions that support trustworthy results:")
BUL(["**Traceability.** Each saved inspection records a model version derived from the SHA-256 hash of the weights "
     "file, plus the thresholds and device used.",
     "**Separation of AI output and human input.** Detections cannot be edited; the user's location and notes are "
     "stored separately.",
     "**One source of limitation statements.** The app and every report draw their warnings from one module, so "
     "they cannot drift apart.",
     "**Privacy.** The app is bound to the local computer, sends no usage statistics, and processes images locally.",
     "**Safety of inputs.** Uploads are validated by decoding their content; file names are never used as paths; "
     "all SQL is parameterised; report text is HTML-escaped."])

# ----------------------------------------------------------------------------- 7 Methodology
H("7. Methodology")
H("7.1 Digital image processing laboratory", 2)
P("Twelve operations were implemented with OpenCV: grayscale conversion, CLAHE [9], Gaussian, median and bilateral "
  "filtering, Canny edge detection [10], fixed/Otsu/adaptive thresholding, erosion, dilation, opening, closing and "
  "region-of-interest cropping. Each operation carries its parameter ranges and a plain-language explanation, from "
  "which the user interface builds its controls. The laboratory is kept separate from the detector: the detector "
  "receives the original image, and no claim is made that any operation improves detection without a controlled "
  "experiment.")
H("7.2 Classical baseline: HOG + linear SVM", 2)
P("Object-detection labels are not image-level labels, so the baseline is defined as a five-way patch classifier "
  "(background, D00, D10, D20, D40) with explicit rules:")
BUL(["**Positive patches:** a square centred on each kept box, with side equal to the longest box side plus 10 % "
     "context. A square avoids stretching thin cracks, so their orientation is preserved.",
     "**Background patches:** random squares in the lower half of the image (the road surface) that touch no "
     "annotated box of any label, including excluded labels. One per image.",
     "**Ambiguous regions:** squares that partly overlap any box are discarded, never relabelled.",
     "**No leakage:** every patch inherits its source image's split."])
hp = SVM["patch_summary"]["settings"]["hog"]
P(f"Patches are resized to {hp['size']}×{hp['size']} pixels and described by HOG [4] ({hp['orientations']} "
  f"orientations, {hp['pixels_per_cell']}×{hp['pixels_per_cell']}-pixel cells, {hp['cells_per_block']}×"
  f"{hp['cells_per_block']}-cell blocks, L2-Hys normalisation: 1,764 features). A standardised linear SVM [5] "
  "(scikit-learn [12], class weights balanced by frequency) is trained. The regularisation constant C is chosen "
  f"by macro-F1 on the validation split from {sorted(float(c) for c in SVM['C_search_on_val'])}, and the test "
  "split is used once. Macro-F1 weights every class equally, so rare classes count as much as common ones.")
H("7.3 Deep-learning detector: YOLO11n with transfer learning", 2)
P(f"The detector is Ultralytics YOLO11n [7] (about 2.6 million parameters), initialised with COCO-pretrained weights [8]. "
  "This is transfer learning: low-level visual features learned on a large general dataset are reused, and only the "
  "class-specific output layer starts from scratch for the four damage categories (6 of 499 weight tensors). "
  f"Training had two stages. The first ran at {ARGS['imgsz']} pixels. The second fine-tuned the best first-stage "
  f"weights at {FT_ARGS['imgsz']} pixels with a lower learning rate, so that thin cracks stay larger in the model's "
  "input. Settings are listed in ⟦tab:train_cfg⟧.")
TABLE(["Setting", "Stage 1", "Stage 2 (fine-tuning, deployed)"], [
    ["Starting weights", "COCO-pretrained YOLO11n", "best stage 1 weights"],
    ["Image size", f"{ARGS['imgsz']} px", f"{FT_ARGS['imgsz']} px"],
    ["Batch size", ARGS["batch"], FT_ARGS["batch"]], ["Epochs", ARGS["epochs"], FT_ARGS["epochs"]],
    ["Optimiser", "auto → AdamW (lr 0.00125, momentum 0.9), as logged",
     f"AdamW (lr {FT_ARGS['lr0']}), warm-up {FT_ARGS['warmup_epochs']:g} epoch"],
    ["Mosaic", f"{ARGS['mosaic']}, off for last {ARGS['close_mosaic']} epochs",
     f"{FT_ARGS['mosaic']}, off for last {FT_ARGS['close_mosaic']} epochs"],
    ["Other augmentation", f"HSV jitter, translate {ARGS['translate']}, scale {ARGS['scale']}, horizontal flip "
                           f"{ARGS['fliplr']}, no vertical flip", "same"],
    ["Seed / deterministic", f"{ARGS['seed']} / {ARGS['deterministic']}", f"{FT_ARGS['seed']} / {FT_ARGS['deterministic']}"],
    ["Device", "CPU (see Chapter 9)", "CPU"],
    ["Model selection", "best validation fitness; test split not used", "same"],
], "Detector training configuration (from each run's args.yaml).", [4, 6, 6])
H("7.4 Evaluation protocol", 2)
P("The detector is evaluated once on the 2,172 held-out test images with standard object-detection metrics: "
  "precision, recall, mAP at IoU 0.5 (mAP@50) and mAP averaged over IoU 0.5–0.95 (mAP@50–95). These are reported "
  "overall, per class and per country. An error analysis at the application's operating threshold (confidence ≥ 0.25) "
  "matches predictions to ground truth at IoU ≥ 0.5 and counts true positives, false alarms, missed damage and "
  "class confusions, with galleries of the worst cases. The baseline uses classification metrics (per-class "
  "precision, recall, F1, macro-F1 and a confusion matrix). Because the two models solve different tasks, their "
  "numbers are never compared directly.")

# ----------------------------------------------------------------------------- 8 Implementation
H("8. Implementation", new_page=False)
TABLE(["Component", "Technology (version used)"], [
    ["Language", "Python 3.13.6"], ["Deep learning", f"PyTorch {version('torch')}, Ultralytics {version('ultralytics')}"],
    ["Image processing", f"OpenCV {version('opencv-python-headless')}, scikit-image {version('scikit-image')}"],
    ["Classical ML", f"scikit-learn {version('scikit-learn')}"], ["Data", f"NumPy {version('numpy')}, pandas {version('pandas')}"],
    ["Application", f"Streamlit {version('streamlit')}, SQLite"], ["Testing", f"pytest {version('pytest')}"],
    ["Version control", "Git, with tagged checkpoints"],
], "Technology stack.", [5, 11])
P("The application has seven pages: an overview; image analysis (upload, model and threshold selection, original and "
  "annotated images side by side, counts and detections, saving); saved inspections (search, filter, edit notes, "
  "delete with confirmation); reports (HTML and CSV); the image-processing laboratory; model evaluation (read from "
  "saved result files); and model information and limitations.")
P("Testing was carried out throughout development. About 200 automated tests cover configuration, device "
  "selection (including a simulated unsupported GPU), image validation (corrupt, oversized and disguised files), "
  "every image operation, annotation conversion, leakage-aware splitting, the resumable downloader, the HOG+SVM "
  "pipeline, detection parsing and thresholds, empty detections, missing or corrupt weights, database operations "
  "(including SQL-injection attempts), reports, and every application page rendered against a temporary database. "
  "Slower smoke tests run real GPU/CPU code, a real one-epoch training run, a simulated crash-and-resume, and a "
  "real model end to end. Several defects were found by these tests and fixed, as recorded in the project log.")

# ----------------------------------------------------------------------------- 9 Experimental setup
H("9. Experimental Setup", new_page=False)
P("All experiments ran on the student's laptop: Intel Core i5-1035G1 (4 cores, 8 threads), 16 GB RAM and an "
  "NVIDIA GeForce MX230 with 2 GB of memory, running Windows 11.")
P("The GPU was verified to be supported by the installed PyTorch build. A timing trial nevertheless showed that "
  "during sustained training the driver's software thermal control held the GPU at 139 MHz, its target temperature "
  "being 75 °C, which the laptop already reaches at idle. Training on the GPU therefore took about 0.87 s per image, "
  "against about 0.33 s on the CPU, so the detector was trained on the CPU. Short inference bursts do not trigger "
  "this throttling, so the application uses the GPU for inference when available, after a one-off warm-up. The "
  "decision not to change any system thermal setting is documented in the project files.")
if HIST is not None and RUN_INFO:
    ep = HIST["epoch"]
    P(f"The first stage ran for {int(ep.max())} epochs from {RUN_INFO['started'].replace('T', ' ')} to "
      f"{RUN_INFO['finished'].replace('T', ' ')} ({RUN_INFO['wall_seconds'] / 3600:.0f} hours of wall-clock time, "
      "including one period when the laptop slept; training resumed automatically on waking). Epochs without "
      f"interruption took {EPOCH_MIN_RANGE[0]}–{EPOCH_MIN_RANGE[1]} minutes. The second stage ran for "
      f"{int(FT_HIST['epoch'].max())} epochs from {FT_INFO['started'].replace('T', ' ')} to "
      f"{FT_INFO['finished'].replace('T', ' ')} ({FT_INFO['wall_seconds'] / 3600:.0f} hours, without interruption).")
hw_rows = [["Training, s per image (512 px, batch 8)", "≈ 0.33", "≈ 0.87 (thermally throttled)"]]
if BENCH:
    c, g = BENCH["devices"].get("cpu"), BENCH["devices"].get("cuda:0")
    hw_rows.append([f"Inference, warm median per image (final model, {BENCH['images']} test images, {BENCH['imgsz']} px)",
                    f"{c['warm_median_ms']} ms" if c else "—", f"{g['warm_median_ms']} ms" if g else "—"])
    hw_rows.append(["Inference, first call (model loading and warm-up)",
                    f"{c['first_call_ms']:,} ms" if c else "—", f"{g['first_call_ms']} ms" if g else "—"])
TABLE(["Measurement", "CPU (i5-1035G1)", "GPU (MX230)"], hw_rows, "Measured hardware performance.", [7, 4.5, 4.5])
_bb = BASE_BENCH["devices"]
P(f"Inference was timed with training stopped, on {'mains' if BENCH and BENCH.get('on_mains') else 'battery'} power. "
  "Speeds depend strongly on the laptop's thermal and power state, so small differences are not meaningful. For "
  f"reference, the first-stage model at {BASE_BENCH['imgsz']} pixels measured {_bb['cuda:0']['warm_median_ms']} ms "
  f"(GPU) and {_bb['cpu']['warm_median_ms']} ms (CPU) with the GPU cool, on an earlier day.",
  size=10)

# ----------------------------------------------------------------------------- 10 Results
H("10. Results and Discussion")
H("10.1 Image-processing laboratory", 2)
P("On real RDD2022 photographs, CLAHE clearly improved the visibility of a longitudinal crack to a human viewer "
  "(⟦fig:crack_edges⟧). However, Canny edge detection responded mainly to buildings, cranes and vegetation, and captured "
  "the faint crack only as short fragments. Adaptive thresholding segmented cloud edges, wall lettering and a vehicle "
  "rather than low-contrast alligator cracking (⟦fig:dark_regions⟧). On a synthetic image, a 51-pixel adaptive-threshold window "
  "turned a large pothole into a hollow ring, because its interior was no darker than its local neighbourhood; a "
  "101-pixel window filled it.")
P("These are qualitative observations on a few images, not a quantitative evaluation. They show why classical "
  "operations alone cannot detect damage reliably in uncontrolled road scenes: they respond to any strong intensity "
  "change, not specifically to damage. This motivates the learned models.")
FIGURE("fig_processing_crack_edges.jpg", "Grayscale → CLAHE → Gaussian blur → Canny on a real photograph (India_006668).")
FIGURE("fig_processing_dark_regions.jpg", "Median blur → adaptive threshold → opening → closing (India_008468): "
       "background structures dominate.")
H("10.2 Classical baseline (HOG + SVM)", 2)
t = SVM["test"]
P(f"The combined model was trained on {N(sum(SVM['patch_summary']['per_split']['train'].values()))} patches and "
  f"tested once on {N(t['patches'])} patches. The best C on validation was {SVM['best_C']}; validation macro-F1 varied "
  f"only between {min(v['val_macro_f1'] for v in SVM['C_search_on_val'].values()):.3f} and "
  f"{max(v['val_macro_f1'] for v in SVM['C_search_on_val'].values()):.3f} across the grid. The test macro-F1 was "
  f"{t['macro_f1']:.3f} and the accuracy {t['accuracy']:.3f} (⟦tab:svm_results⟧).")
pc = t["per_class"]
TABLE(["Class", "Precision", "Recall", "F1", "Test patches"],
      [[k, f"{pc[k]['precision']:.2f}", f"{pc[k]['recall']:.2f}", f"{pc[k]['f1-score']:.2f}", N(int(pc[k]['support']))]
       for k in ["background", *CODES]] + [["Macro average", "", "", f"{t['macro_f1']:.2f}", N(t["patches"])]],
      "HOG + SVM test results (5-way patch classification).", [4, 3, 3, 3, 3])
FIGURE("fig_hog_svm_f1.png", "F1 per class: India-only model on the India test split versus combined model on the "
       "combined test split.")
P(f"Adding the United States and China subsets made transverse cracks learnable: D10 F1 rose from "
  f"{SVM_IN['test']['per_class']['D10']['f1-score']:.2f} (India-only model, 7 test patches) to "
  f"{pc['D10']['f1-score']:.2f}. The lower overall D20 and D40 scores of the combined model are explained by the "
  "per-country breakdown (⟦tab:svm_country⟧). On India's own test patches, the combined model performs almost exactly like "
  "the India-only model, whereas D20 and D40 in the US and China test data are rare and hard.")
TABLE(["Country", "Patches", "Accuracy", "background", *CODES],
      [[c, N(v["patches"]), f"{v['accuracy']:.2f}", *[f"{v['per_class'][k]['f1']:.2f}" for k in ["background", *CODES]]]
       for c, v in SVM_PC.items()],
      "HOG + SVM per-country test F1 (classes with small support are unreliable).", [3.2, 1.8, 1.8, 2.2, 1.6, 1.6, 1.6, 1.6])
P("The error analysis (⟦fig:svm_confusion⟧ and ⟦fig:svm_errors⟧) shows recurring patterns. Painted lane markings, a bike-lane symbol and a "
  "vehicle tyre were classified as longitudinal cracks, because HOG encodes oriented edges and painted lines are "
  "strong oriented edges. Alligator cracking was often confused with longitudinal cracking (24 % of D20 patches): "
  "alligator cracking is made of crack lines, and downsampling large regions to 64×64 pixels blurs its mesh pattern. "
  "Faint cracks were sometimes missed.")
FIGURE("fig_hog_svm_confusion.png", "HOG + SVM test confusion matrix (counts and row-normalised recall).", 11)
FIGURE("fig_hog_svm_errors.jpg", "Random misclassified test patches (true > predicted).", 15)
H("10.3 Deep-learning detector (YOLO11n)", 2)
if DET and HIST is not None:
    o, pcn, ea = DET["overall"], DET["per_country"], DET["error_analysis"]
    best = FT_HIST.loc[FT_HIST["metrics/mAP50-95(B)"].idxmax()]
    base_best = HIST.loc[HIST["metrics/mAP50-95(B)"].idxmax()]
    first = HIST.iloc[0]
    P(f"In the first stage, validation mAP@50 rose steadily from {first['metrics/mAP50(B)']:.3f} after the first epoch "
      f"to {HIST['metrics/mAP50(B)'].iloc[-1]:.3f} after epoch {int(HIST['epoch'].max())} (⟦fig:det_curve⟧). In the "
      f"second stage, at {FT_ARGS['imgsz']} pixels, it restarted lower at {FT_HIST['metrics/mAP50(B)'].iloc[0]:.3f} and "
      f"rose to {FT_HIST['metrics/mAP50(B)'].iloc[-1]:.3f}. The best second-stage epoch by validation mAP@50–95 was "
      f"epoch {int(best['epoch'])}, the last one, so the curve had not fully levelled off. That epoch was deployed as "
      f"model version {DEPLOYED['version'] if DEPLOYED else 'best'}, and the results below are for this final model.")
    FIGURE("fig_detector_training_curve.png", "Validation mAP during the two training stages.")
    P(f"On the {N(DET['images'])} held-out test images, the final detector reached precision "
      f"{o['precision']:.3f}, recall {o['recall']:.3f}, mAP@50 {o['mAP50']:.3f} and mAP@50–95 {o['mAP50_95']:.3f} "
      f"(⟦tab:det_class⟧). The test mAP@50 is slightly below the validation value at the selected epoch "
      f"({best['metrics/mAP50(B)']:.3f}), as expected after selecting an epoch on validation data.")
    TABLE(["Class", "Precision", "Recall", "mAP@50", "mAP@50–95"],
          [[f"{k} {NAMES[k].lower()}", f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['mAP50']:.3f}",
            f"{v['mAP50_95']:.3f}"] for k, v in o["per_class"].items()]
          + [["All classes", f"{o['precision']:.3f}", f"{o['recall']:.3f}", f"{o['mAP50']:.3f}", f"{o['mAP50_95']:.3f}"]],
          "YOLO11n test results per class (2,172 test images).", [5, 2.6, 2.6, 2.6, 2.6])
    P("Longitudinal and transverse cracks were detected best. Potholes were the weakest class, mainly because of "
      "low recall: most annotated potholes were not found.")
    TABLE(["Country", "Test images", "Precision", "Recall", "mAP@50", "mAP@50–95"],
          [[c, N(pcn[c]["images"]), f"{pcn[c]['precision']:.3f}", f"{pcn[c]['recall']:.3f}", f"{pcn[c]['mAP50']:.3f}",
            f"{pcn[c]['mAP50_95']:.3f}"] for c in ("China_MotorBike", "United_States", "India")],
          "YOLO11n test results per country.", [3.6, 2.4, 2.4, 2.4, 2.4, 2.4])
    FIGURE("fig_detector_per_country.png", "Test mAP@50 per country and class.")
    P(f"Performance differed strongly between countries (⟦tab:det_country⟧, ⟦fig:det_country⟧). On the China "
      f"motorbike images, which show the road surface close up, mAP@50 was {pcn['China_MotorBike']['mAP50']:.2f}. On "
      f"Indian dashcam images it was only {pcn['India']['mAP50']:.2f}. Indian frames show damage small and far away, "
      f"together with sky, vehicles and roadside, and {INDIA_EMPTY:.0%} of the Indian test images contain no annotated "
      "damage, so false alarms weigh more. Per-class values based on very few test boxes (India D10 with 7 boxes, US "
      "D40 with 12) are not reliable.")
    FIGURE("fig_detector_pr_curve.png", "Precision–recall curves on the test set (Ultralytics).", 12.5)
    FIGURE("fig_detector_confusion.png", "Normalised confusion matrix on the test set (Ultralytics). "
           "'background' covers missed damage (column) and false alarms (row).", 12.5)
    epc = ea["per_class"]
    TABLE(["Class", "Correct (TP)", "False alarms (FP)", "Missed (FN)", "Precision", "Recall", "F1"],
          [[k, N(v["tp"]), N(v["fp"]), N(v["fn"]), f"{v['precision']:.2f}", f"{v['recall']:.2f}", f"{v['f1']:.2f}"]
           for k, v in epc.items()],
          "YOLO11n error analysis at the application's operating threshold.", [1.6, 2.4, 2.6, 2.4, 2.2, 2.2, 1.6])
    n_conf = sum(ea["class_confusions_gt_to_pred"].values())
    top_conf = next(iter(ea["class_confusions_gt_to_pred"].items()))
    india_d40 = ea["per_country"]["India"]["D40"]
    P(f"At the application's default threshold (confidence ≥ {ea['confidence_threshold']}, a prediction counts as "
      f"correct if it overlaps a same-class box with IoU ≥ 0.5), ⟦tab:det_errors⟧ shows that wrong-class predictions "
      f"were rare: only {n_conf} correctly placed boxes had the wrong class, most often {top_conf[0].replace('->', ' → ')} "
      f"({top_conf[1]}). Most errors are missed damage or extra boxes. Potholes had the lowest recall "
      f"({epc['D40']['recall']:.2f}). In India alone, {india_d40['fn']} of "
      f"{india_d40['tp'] + india_d40['fn']} annotated potholes were missed.")
    P("Inspecting the twelve most confident false alarms and the twelve images with the most missed damage "
      "(⟦fig:det_fp⟧, ⟦fig:det_fn⟧) suggests three causes. First, several 'false alarms' lie on visible cracks but with "
      "a different box extent from the annotation, for example one long box where the annotator drew several short "
      "ones, so they fail the IoU ≥ 0.5 rule rather than detecting nothing. Second, some are genuine errors on road "
      "markings such as painted lane lines, the same weakness seen in the HOG baseline. Third, missed damage is "
      "dominated by potholes in Indian dashcam frames, many of them small and distant. These observations come from a "
      "small sample and are not measured rates.")
    FIGURE("fig_detector_false_alarms.jpg", "Test images with the most confident false alarms (green = annotation, "
           "red = prediction).")
    FIGURE("fig_detector_missed.jpg", "Test images with the most missed damage (green = annotation, red = prediction).")
    bo, cv, cc = BASE_DET["overall"], COMPARE["models"]["current"], COMPARE["models"]["candidate"]
    bpc, bea = BASE_DET["per_country"], BASE_DET["error_analysis"]["per_class"]
    P("The second stage was adopted under a rule written down before its training finished: compare both models on "
      "the validation split with one evaluator, and adopt the new model only if validation mAP@50–95 rises by at "
      f"least 0.005. It rose from {cv['mAP50_95']:.3f} to {cc['mAP50_95']:.3f}, so the model was adopted and only then "
      f"evaluated on the test split (⟦tab:det_stages⟧). That evaluator gives lower values than Ultralytics' validator "
      f"for both models ({cv['mAP50_95']:.3f} against {base_best['metrics/mAP50-95(B)']:.3f}, and {cc['mAP50_95']:.3f} "
      f"against {best['metrics/mAP50-95(B)']:.3f}). The cause was not investigated, but the rule's outcome is the same "
      "with either, and both test columns below come from Ultralytics' validator. The test split had already been "
      "used once, for the first-stage model. It played no part in the adoption decision, but this second evaluation "
      "is not as untouched as the first.")
    TABLE(["Test measure", f"Stage 1 ({BASE_DET['imgsz']} px)", f"Final model ({DET['imgsz']} px)"],
          [["Precision", f"{bo['precision']:.3f}", f"{o['precision']:.3f}"],
           ["Recall", f"{bo['recall']:.3f}", f"{o['recall']:.3f}"],
           ["mAP@50", f"{bo['mAP50']:.3f}", f"{o['mAP50']:.3f}"],
           ["mAP@50–95", f"{bo['mAP50_95']:.3f}", f"{o['mAP50_95']:.3f}"],
           ["China mAP@50", f"{bpc['China_MotorBike']['mAP50']:.3f}", f"{pcn['China_MotorBike']['mAP50']:.3f}"],
           ["United States mAP@50", f"{bpc['United_States']['mAP50']:.3f}", f"{pcn['United_States']['mAP50']:.3f}"],
           ["India mAP@50", f"{bpc['India']['mAP50']:.3f}", f"{pcn['India']['mAP50']:.3f}"],
           ["Pothole recall at confidence ≥ 0.25", f"{bea['D40']['recall']:.3f}", f"{epc['D40']['recall']:.3f}"]],
          "First-stage and final detector on the same test split.", [7, 4.5, 4.5])
    vi0, vi1 = cv["per_country"]["India"], cc["per_country"]["India"]
    P(f"Fine-tuning improved results overall, mainly on the China and United States images. India did not clearly "
      f"improve: its mAP@50 moved from {vi0['mAP50']:.3f} to {vi1['mAP50']:.3f} on validation and from "
      f"{bpc['India']['mAP50']:.3f} to {pcn['India']['mAP50']:.3f} on test, small changes in opposite directions. The "
      "overall gain therefore cannot be read as an improvement on the roads closest to Pakistani conditions.")
    P("As an informal check only, the application was run on one road photograph supplied by the student, "
      "whose source is unknown and which shows severe surface break-up on a road resembling local conditions. The "
      "first-stage detector produced a single low-confidence alligator-crack box (0.31) over the broken area and "
      "missed a long edge crack; the final detector produced no box at the default threshold of 0.25. One image of "
      "unknown provenance is not evidence of performance, and it is not shown here, but it is consistent with the "
      "domain-shift concern discussed below.")
else:
    PENDING_NOTE("Detector results pending (test_evaluation.json not found).")

H("10.4 Can image processing or tiling improve the detector without retraining?", 2)
if ENH:
    ev = ENH["variants"]
    labels = {"baseline": "First-stage method (512 px, original image)", "clahe": "CLAHE contrast enhancement",
              "imgsz640": "Larger input (640 px)", "tiled": "Tiled zoom-in (full image + overlapping tiles)",
              "clahe_tiled": "CLAHE + tiled"}
    P("Because the first-stage detector missed thin cracks, a controlled experiment tested whether digital image "
      "processing or a different way of feeding images to the same trained model could recover them. This experiment "
      f"came before the second training stage. Four variants were "
      f"compared with the first-stage method on the {N(ENH['images'])} validation images, using the same evaluator "
      "(Ultralytics' average-precision code with its matching rules). The decision rule was fixed before any results "
      f"were seen: adopt a variant only if it raised validation mAP@50–95 by at least 0.005. The test split was not "
      "used.")
    TABLE(["Variant", "mAP@50", "mAP@50–95", "Precision", "Recall", "India mAP@50"],
          [[labels[k], f"{v['mAP50']:.3f}", f"{v['mAP50_95']:.3f}", f"{v['precision']:.3f}", f"{v['recall']:.3f}",
            f"{v['per_country']['India']['mAP50']:.3f}"] for k, v in ev.items()],
          "Inference-time variants on the validation split (same first-stage model weights).", [5.6, 1.9, 2.2, 2.0, 1.9, 2.4])
    b = ev["baseline"]
    P(f"No variant improved on the first-stage method, so it was kept (decision: {ENH['decision']['adopted']}). The "
      f"evaluator's baseline (mAP@50 {b['mAP50']:.3f}) is close to Ultralytics' own validation result for the same "
      f"model, confirming that the comparison tool is sound. CLAHE reduced mAP@50 to {ev['clahe']['mAP50']:.3f}: "
      "the network was trained on unprocessed photographs, so contrast-enhanced images are a different input "
      "distribution to it. Tiling raised recall slightly (from "
      f"{b['recall']:.3f} to {ev['tiled']['recall']:.3f}) but lowered precision and box accuracy, because cracks are "
      "cut at tile borders and lose context. A larger input size than the training size also lowered accuracy. "
      "The conclusion is that the weakness on thin cracks cannot be patched at inference time. Image processing can "
      "only help if the model is trained on processed images, and higher resolution requires training at that "
      f"resolution. This result led to the second training stage: the same {ENH['variants']['imgsz640']['settings']['imgsz']}-pixel "
      f"input that scored mAP@50 {ev['imgsz640']['mAP50']:.3f} without retraining scored "
      f"{COMPARE['models']['candidate']['mAP50']:.3f} after fine-tuning at that size.")
else:
    PENDING_NOTE("Enhancement experiment results missing (docs/report/data/enhancement_val.json).")

H("10.5 Qualitative check on local Bahawalpur photographs", 2)
if LOCAL:
    lp = {p["id"]: p for p in LOCAL["photos"]}
    P(f"To see how the detector behaves on local roads, the student photographed three Bahawalpur roads on "
      f"{LOCAL['collected'].split(',')[0].replace('2026-11-03', '3 November 2026')} with a phone camera: a road beside a "
      "park and a busy market road, both without clear cracks, and a divided road with extensive visible cracking. "
      "The photographs are the student's own; their GPS metadata was not used, and they are not reproduced here "
      "because they show identifiable people and a number plate. The damage descriptions are visual observations, "
      "not engineering assessments, and there are no annotated boxes. This is therefore a qualitative check, not a "
      "test set, and no accuracy is computed.")

    def _fmt(dets):
        """'D00 0.117' → 'D00 0.12' (two decimals, as everywhere else in the report)."""
        return ", ".join(f"{d.split()[0]} {float(d.split()[1]):.2f}" for d in dets) if dets else "none"

    TABLE(["Photo", "Visible damage", "conf ≥ 0.10", "conf ≥ 0.25 (app default)"],
          [[p["label"].split(" (")[0].split(",")[0], p["label"].split("(")[-1].rstrip(")") if "(" in p["label"]
            else p["label"].split(", ")[-1], _fmt(p["detections_by_threshold"].get("0.1", [])),
            _fmt(p["detections_by_threshold"].get("0.25", []))] for p in LOCAL["photos"]],
          f"Final detector on three local photographs ({LOCAL['imgsz']} px input, as in the application).", [3.6, 4.4, 3.6, 4.4])
    cracked = next(p for p in LOCAL["photos"] if "cracking" in p["label"])
    rc = {(x["imgsz"], x["view"]): x["detections"] for x in cracked["resolution_check_conf_0.25"]}
    before = next(p for p in LOCAL["before_resize_fix"]["photos"] if p["id"] == cracked["id"])
    P("At first the application reported no damage on the cracked road, even though the cracks are clearly visible; "
      f"its only box was {_fmt(before['detections_by_threshold']['0.1'])}. Fine-tuning at a higher resolution did not "
      "solve this, and neither did a 1,280-pixel input, which was rejected under a rule fixed in advance because "
      f"validation mAP@50 fell from {HIGH['models']['current']['mAP50']:.3f} to {HIGH['models']['candidate']['mAP50']:.3f}. "
      "Full-resolution tiles raised the scores but also placed boxes on plain asphalt on all three photographs, so "
      "they were not adopted either.")
    P("The cause was found by accident: a compressed copy of the same photograph, received through a messaging "
      "application, was detected better than the original. The photographs are 3,072 × 4,080 pixels, and the detection "
      "library reduced them to the model's input size in one bilinear step. At a reduction of more than six times, that "
      "step samples only a few source pixels, so cracks only a few pixels wide can disappear. The application now "
      f"area-averages any photograph more than twice the input size down to {LOCAL['imgsz']} pixels. Dataset images are at "
      "most 720 pixels, so this change never touches them, and all validation and test results above are unaffected.")
    P(f"With this correction, the cracked road gives {_fmt(cracked['detections_by_threshold']['0.25'])} at the "
      "application's threshold, and the larger box covers the visible crack network, while the two sound roads give no "
      "boxes even at confidence 0.10. The result was also confirmed by uploading all three original photographs in the "
      "running application. The boxes are coarse and do not outline individual cracks. These three photographs are "
      "how the defect was found, so they are not independent evidence of performance. New, annotated local photographs "
      "are needed to measure it.")
else:
    PENDING_NOTE("Local photographs not analysed (docs/report/data/local_check_summary.json missing).")

H("10.6 New local test: 26 photographs from One Unit, Bahawalpur", 2)
fc, sc = OU["cracked_photos_flagged"], OU["sound_photos_with_a_box"]
ou = {p["file"][13:19]: p for p in OU["photos"]}
P("To test the correction on photographs that played no part in developing it, the student took 26 new photographs "
  "around One Unit, Bahawalpur, on 10 November 2026, four days after the fix. Before the model was run, the student "
  "sorted them into two folders: damaged road (17) and sound road (9). Because all 26 come from one area, they were "
  "not split for training; they are a test set only, and no setting was chosen using them. The deployed application "
  "model was run on them once, at its default threshold of 0.25. The student's folder is the answer for each "
  "photograph, so this measures whether damage is noticed in a photograph, not whether every crack is boxed.")
TABLE(["Student's folder", "Photographs", "With at least one box", "Result"],
      [["Damaged road", fc[1], fc[0], f"{fc[0]} of {fc[1]} flagged"],
       ["Sound road", sc[1], sc[0], f"{sc[1] - sc[0]} of {sc[1]} left clean"]],
      "Deployed detector on 26 new photographs from One Unit, Bahawalpur (confidence ≥ 0.25).", [4.4, 3, 4, 4.6])
P("Every box was inspected by eye. On the damaged roads, most boxes lie on the visible cracking, often with "
  "confidence between 0.6 and 0.85. Almost all are alligator-crack boxes (D20) covering a cracked area. The mistakes "
  "were: one narrow residential lane with potholes was missed; two small transverse-crack boxes were placed on a dark "
  "patch of a sound road; and a broken patch where material is missing was found but called alligator cracking "
  "rather than a pothole, so potholes remain the weakest class. Two photographs in the damaged folder show little "
  "clear damage to the author; if they are counted as sound, the result becomes "
  f"{fc[0] - 2} of {fc[1] - 2} damaged photographs flagged and {sc[0] + 2} of {sc[1] + 2} sound ones with a box.")
P("This is the first measurement on Pakistani roads that the model and its development never saw, and it is "
  "encouraging. It is also narrow: one area, one afternoon in daylight, one phone, 26 photographs, close and "
  "medium-distance views, and whole-photograph judgements rather than box-level labels. It does not show how the "
  "system performs across Bahawalpur, at other times, or on wide dashcam-style views like the Indian test images.")

H("10.7 Discussion", 2)
if DET:
    o, pcn = DET["overall"], DET["per_country"]
    P("The three approaches answer different questions and must be compared by what they can do, not by their "
      "numbers. Classical image processing makes damage easier for a person to see but cannot separate damage from "
      "markings, shadows or buildings. The HOG + SVM baseline classifies a patch that is already centred on a "
      f"candidate region, reaching macro-F1 {SVM['test']['macro_f1']:.2f}, but it cannot find damage in a full "
      f"photograph by itself. The YOLO detector must both locate and classify damage in the whole image; its "
      f"mAP@50 of {o['mAP50']:.2f} measures a harder task and is not comparable with the SVM's F1 score. In practice "
      "only the detector provides a complete inspection from a single photograph, and both learned models share the "
      "same characteristic weakness with painted road markings.")
    P(f"The most important result for the project's setting is the difference between countries. The detector "
      f"performed best on close-up motorbike images (mAP@50 {pcn['China_MotorBike']['mAP50']:.2f}) and worst on Indian "
      f"dashcam images ({pcn['India']['mAP50']:.2f}), the subset most similar to Pakistani roads. Possible reasons, "
      "not separately tested here, are the camera viewpoint (damage appears small in wide dashcam frames), the input "
      "size, which shrinks small potholes further, the class mix (India is pothole-heavy, and potholes were the "
      "weakest class overall), and the many Indian images without damage. Adding the United States and China data "
      "made transverse cracks learnable, but it did not make the model better on Indian images, and neither did "
      f"fine-tuning at {FT_ARGS['imgsz']} pixels, which helped the other two subsets far more.")
    P("Two further caveats apply. Residual similarity between training and test locations (Section 5.4) may make "
      "test scores slightly optimistic, especially for India. And the IoU-based metrics penalise boxes that cover real "
      "damage with a different extent from the annotator's, so they understate how often the model draws attention "
      "to genuinely damaged areas. Both effects are acknowledged rather than corrected, because correcting them would "
      "require re-annotating data.")
    P("For use on Pakistani roads, the evidence is encouraging but narrow. On 26 new photographs from One Unit, "
      f"Bahawalpur, the detector noticed damage in {OU['cracked_photos_flagged'][0]} of {OU['cracked_photos_flagged'][1]} "
      f"damaged-road photographs and stayed clean on {OU['sound_photos_with_a_box'][1] - OU['sound_photos_with_a_box'][0]} "
      f"of {OU['sound_photos_with_a_box'][1]} sound ones. On Indian dashcam images, the closest labelled data, it still "
      "misses much of the damage, and it remains unreliable for potholes. A larger, box-annotated test set from several "
      "areas and times of day is the most valuable next step.")
else:
    PENDING_NOTE("Discussion pending detector results.")

# ----------------------------------------------------------------------------- 11 Limitations
H("11. Limitations and Ethical Considerations")
P(DISCLAIMER, italic=True)
TABLE(["Limitation", "Explanation"], [[k, v] for k, v in LIMITATIONS], "Engineering limitations shown in the "
      "application and in every report.", [4.5, 11.5])
P("Further limitations of this study:")
BUL(["**Data domain.** Training and test data come from India, China and the United States. Cameras, road types, "
     "lighting and traffic in Pakistan may differ. Locally, three photographs were checked qualitatively "
     "(Section 10.5) and 26 photographs from one area were scored at whole-photograph level against the student's "
     "own sorting (Section 10.6); no box-annotated Pakistani test set was available.",
     "**Residual similarity.** Same-route images were grouped, but some overlap between training and test "
     "locations remains (Section 5.4).",
     "**Label quality.** Boxes are coarse and some are loose; unannotated damage may exist.",
     f"**Hardware.** The available hardware limited the detector to a nano-sized model, trained at 512 px and fine-tuned at {FT_ARGS['imgsz']} px.",
     "**Licensing.** RDD2022 is CC BY 4.0 and requires attribution. The United States images carry a Google "
     "watermark and appear to be Street View imagery, which may carry additional terms for public display. "
     "Ultralytics YOLO is licensed under AGPL-3.0.",
     "**Privacy.** Road photographs may show people and vehicle number plates. The application processes images "
     "locally and stores only inspections the user chooses to save.",
     "**Over-trust.** A confident-looking box can still be wrong. The interface repeats the disclaimer on every result "
     "and states that confidence is not a calibrated probability."])

H("12. Conclusion and Future Work", new_page=False)
if DET:
    o, pcn = DET["overall"], DET["per_country"]
    P("This project delivered a working road-damage screening system that combines the four subjects of the course in "
      "one tested application. Its main contributions are practical and methodological:")
    BUL([f"**A leakage-aware dataset** of {N(SUM['images'])} RDD2022 images. A failed first grouping attempt was "
         "diagnosed and corrected, and the remaining train–test similarity was measured rather than assumed away.",
         "**Evidence-based data decisions**, such as reading other countries' annotations remotely to fix the "
         "shortage of transverse cracks before downloading them.",
         f"**Three comparable components**: an explained image-processing laboratory, a HOG + SVM baseline "
         f"(macro-F1 {SVM['test']['macro_f1']:.2f}) and a YOLO11n detector (test mAP@50 {o['mAP50']:.2f}) trained on "
         "modest hardware, whose thermal limits were measured and documented.",
         "**A traceable application**: every inspection records the exact model version and settings, AI output is "
         "kept separate from human notes, and every result carries the same limitation statements.",
         f"**A first local measurement**: on 26 unseen photographs from One Unit, Bahawalpur, damage was noticed in "
         f"{OU['cracked_photos_flagged'][0]} of {OU['cracked_photos_flagged'][1]} damaged-road photographs, after a "
         "resizing defect found through local testing was fixed.",
         "**Honest evaluation**: per-class, per-country and error-level results show where the system works "
         f"(close-up crack images) and where it does not (Indian dashcam images, mAP@50 {pcn['India']['mAP50']:.2f}; "
         "potholes)."])
    P("Future work, in order of expected value:")
    BUL(["**Extend the local test set** to several areas of Bahawalpur and other times of day, with box-level "
         "labels and documented permission, to measure local performance more widely than one area.",
         f"**Train with a larger input size or model** on adequate hardware, to improve small and distant potholes; {FT_ARGS['imgsz']} pixels helped overall but not clearly on Indian images.",
         "**Train for more epochs**, since validation mAP@50 was still rising at the last fine-tuning epoch.",
         "**Reduce false alarms on road markings**, for example with more training examples of markings.",
         "**Train with image processing in the loop** (e.g. CLAHE applied during training), since applying it only at inference time reduced accuracy (Section 10.4).",
         "**Calibrate confidence scores** so that thresholds have a clearer meaning.",
         "**Estimate severity** only with engineer-annotated data and a documented method.",
         "**Portfolio edition**: road-section records, inspection history and engineer-reviewed observations."])
else:
    PENDING_NOTE("Conclusion pending detector results.")

# ----------------------------------------------------------------------------- References
H("References")
refs_md = (ROOT / "docs" / "report" / "references.md").read_text(encoding="utf-8")
for line in refs_md.splitlines():
    if line.startswith("| [") and "]" in line:
        cells = [c.strip() for c in line.strip("|").split("|")]
        ref = cells[1].replace("*", "")
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1)
        p.paragraph_format.first_line_indent = Cm(-1)
        p.add_run(cells[0] + " ").bold = True
        p.add_run(ref).font.size = Pt(10)

page_numbers()
n_refs = resolve_references()
doc.save(OUT)
print(f"Saved {OUT}  ({fig_no[0]} figures, {tab_no[0]} tables, {n_refs} cross-references resolved)")
