"""Build a Word presenter's guide for each subject presentation.

Usage (after docs/presentation/build/build_subject_slides.js):
    .venv\\Scripts\\python.exe scripts\\build_subject_guides.py
Output: docs/presentation/subjects/<deck>_Guide.docx

Each guide shows every slide (exported through PowerPoint), what to say about it (the slide's speaker notes),
likely questions with answers, and the key numbers. Numbers are read from result files; nothing else is written.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402

CFG = load_config()
ROOT = CFG.root
SUBJ = ROOT / "docs" / "presentation" / "subjects"


def jload(*p) -> dict:
    return json.loads(ROOT.joinpath(*p).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- numbers (read-only)
DET = jload("models", "detector", "runs", "finetune_640_e10", "test_evaluation.json")
BASE = jload("models", "detector", "runs", "combined_v1_yolo11n_512_cpu_e20", "test_evaluation.json")
COMPARE = jload("docs", "report", "data", "finetune_val.json")
HIGH = jload("docs", "report", "data", "high_detail_val.json")
ENH = jload("docs", "report", "data", "enhancement_val.json")
OU = jload("docs", "report", "data", "one_unit_check.json")
BENCH = jload("models", "detector", "inference_benchmark.json")
SUM = jload("data", "processed", "rdd_combined_v1", "summary.json")
SVM_DIR = sorted((ROOT / "models" / "hog_svm").glob("rdd_combined_v1_*"))[-1]
SVM = json.loads((SVM_DIR / "metrics.json").read_text(encoding="utf-8"))
SVM_IN = json.loads((sorted((ROOT / "models" / "hog_svm").glob("rdd_india_v2_*"))[-1] / "metrics.json").read_text(encoding="utf-8"))
O, PC = DET["overall"], DET["per_country"]
OUF, OUS = OU["cracked_photos_flagged"], OU["sound_photos_with_a_box"]
EV = ENH["variants"]
HP = SVM["patch_summary"]["settings"]["hog"]
N = lambda x: f"{x:,}"  # noqa: E731

DECKS = {
    "1_Digital_Image_Processing": {
        "title": "Digital Image Processing",
        "intro": "This guide accompanies the Digital Image Processing presentation. It shows how image processing is used "
                 "throughout the project: to explore photographs, to keep the dataset honest, to prepare every photograph "
                 "for the model, and to test whether enhancement helps.",
        "qa": [
            ("What is CLAHE, and why not ordinary histogram equalisation?",
             "CLAHE (Contrast Limited Adaptive Histogram Equalisation) equalises contrast in small tiles of the image rather "
             "than over the whole image, so a dark road and a bright sky are each enhanced locally. The 'contrast limit' "
             "stops it from amplifying noise in flat areas. Ordinary equalisation uses one histogram for the whole photo, "
             "so the sky and the road compete."),
            ("If CLAHE makes cracks easier to see, why did it make the detector worse?",
             f"The detector learned from ordinary photographs. Enhanced photographs look different from everything it saw "
             f"in training, so its score fell from {EV['baseline']['mAP50']:.2f} to {EV['clahe']['mAP50']:.2f} on the "
             "validation set. Enhancement only helps a model if the model is also trained on enhanced images."),
            ("Why not just use Canny edges to find cracks?",
             "Canny marks every strong change in brightness. On real roads that includes buildings, trees, lane markings, "
             "shadows and car edges. It has no idea which edges are damage. A learned model is needed to tell them apart."),
            ("What exactly was the resizing bug?",
             "The detection library shrank large phone photos (about 4,080 pixels tall) to the model's 640-pixel input in "
             "one bilinear step. Bilinear interpolation reads only the few pixels nearest each output pixel, so when "
             "shrinking about 6.4 times most pixels are skipped and a crack two or three pixels wide can disappear. This is "
             "aliasing. The fix shrinks large photos by area averaging, which uses every pixel."),
            ("How do you know the fix did not change your test scores?",
             "It only applies to images more than twice the model's input size, and the largest dataset image is 720 "
             "pixels. So every dataset image takes exactly the same path as before."),
            ("What is a perceptual hash, and why use it?",
             "A perceptual hash is a short fingerprint of what an image looks like. The difference hash (dHash) shrinks "
             "the photo to a tiny grey image and records whether each pixel is brighter than its neighbour, giving 256 "
             f"bits. Photos within {SUM['settings']['dup_distance']} bits are treated as the same place and kept in the "
             "same split, so the test set does not contain near-copies of training photos."),
            ("Why do thresholding results depend so much on settings?",
             "Adaptive thresholding compares each pixel with the average of a window around it. If the window is smaller "
             "than the object, the middle of a large dark pothole looks 'normal' compared with its surroundings, so only "
             "its rim is marked. A larger window fixes that pothole but may fail on smaller damage."),
            ("Does the app change the original photo?",
             "No. Every operation works on a copy. The stored original is unchanged, and boxes are drawn on a separate "
             "annotated copy."),
        ],
        "numbers": [
            ("Image-processing operations in the lab", "12"),
            ("Validation mAP@50: no change vs CLAHE", f"{EV['baseline']['mAP50']:.2f} vs {EV['clahe']['mAP50']:.2f}"),
            ("Perceptual hash size and threshold", f"{SUM['settings']['hash_bits']} bits, ≤ {SUM['settings']['dup_distance']}"),
            ("Phone photo → model input", "3,072 × 4,080 → 640 pixels (6.4× smaller)"),
            ("One Unit photos after the fix", f"{OUF[0]} of {OUF[1]} damaged flagged; {OUS[1] - OUS[0]} of {OUS[1]} sound clean"),
        ],
    },
    "2_Machine_Learning": {
        "title": "Machine Learning",
        "intro": "This guide accompanies the Machine Learning presentation. It covers the classical approach: cutting "
                 "patches from labelled road photos, describing them with HOG features, and classifying them with a "
                 "linear support vector machine, with a fair train/validation/test split.",
        "qa": [
            ("Why did you use patches instead of whole images?",
             "The dataset labels are boxes, not one label per photo, and a single photo often contains several damage "
             "types. Cutting a patch around each box gives one clear label per input, which is what a standard classifier "
             "needs."),
            ("What does HOG measure?",
             f"Histogram of Oriented Gradients divides the {HP['size']} × {HP['size']} patch into "
             f"{HP['pixels_per_cell']} × {HP['pixels_per_cell']}-pixel cells. In each cell it counts how strongly edges "
             f"point in each of {HP['orientations']} directions. Cells are normalised in groups to reduce the effect of "
             "lighting. Cracks are lines, so their edge directions are a natural description."),
            ("Why a linear SVM and not another classifier?",
             "HOG gives many features (1,764 per patch) and a linear SVM handles many features well, trains quickly on "
             f"{N(sum(SVM['patch_summary']['per_split']['train'].values()))} patches, and is easy to explain. It is a strong, "
             "standard baseline for HOG features."),
            ("What does the parameter C do?",
             "C sets how much the SVM is punished for misclassifying training patches. A small C allows more mistakes "
             "for a wider, smoother margin; a large C fits the training data tightly and can overfit. C was chosen on the "
             f"validation set; the best value was {SVM['best_C']}."),
            ("Why macro-F1 rather than accuracy?",
             "The classes are imbalanced: there are far more background and longitudinal-crack patches than potholes. A "
             "model could get decent accuracy while ignoring rare classes. Macro-F1 averages F1 over the classes equally, "
             "so every class matters."),
            ("What is data leakage, and how did you prevent it?",
             "Leakage is when information from the test set gets into training, making scores look better than they are. "
             "Here the main risk was near-identical photos of the same place appearing in both. Photos were grouped by "
             "perceptual hash, and each whole group went into a single split."),
            ("Why is alligator cracking the hardest class?",
             "Alligator cracking is made of crack lines, so HOG sees it as similar to a longitudinal crack, and shrinking "
             "a large cracked area to 64 × 64 pixels blurs its mesh pattern."),
            ("Can you compare the SVM's F1 with the detector's mAP?",
             "No. The SVM classifies a patch that is already centred on a possible defect; the detector must find the "
             "damage in a whole photo and classify it. They are different tasks with different scores."),
        ],
        "numbers": [
            ("Dataset", f"{N(SUM['images'])} photos; split {N(SUM['splits']['train']['images'])} / "
                        f"{N(SUM['splits']['val']['images'])} / {N(SUM['splits']['test']['images'])}"),
            ("HOG features per patch", "1,764"),
            ("Best C (chosen on validation)", str(SVM["best_C"])),
            ("Test macro-F1 / accuracy", f"{SVM['test']['macro_f1']:.2f} / {SVM['test']['accuracy']:.2f}"),
            ("Transverse-crack F1: India only → three countries",
             f"{SVM_IN['test']['per_class']['D10']['f1-score']:.2f} → {SVM['test']['per_class']['D10']['f1-score']:.2f}"),
        ],
    },
    "3_Deep_Learning": {
        "title": "Deep Learning",
        "intro": "This guide accompanies the Deep Learning presentation. It covers the YOLO11n object detector: how it "
                 "works, how it was trained by transfer learning on a laptop, how it was measured, and how it performed on "
                 "the test set and on new photographs of Bahawalpur roads.",
        "qa": [
            ("What is transfer learning?",
             "Starting from a network already trained on a large dataset (COCO), and continuing its training on your own "
             "data. The early layers already recognise edges and textures, so only the task-specific parts must be "
             "learned. It needs far less data and computing time than training from zero."),
            ("Why YOLO11n, the smallest version?",
             "Training had to run on a laptop. The GPU throttled to 139 MHz from heat, so training ran on the CPU. The "
             "nano model (about 2.6 million parameters) was the largest that could be trained in reasonable time."),
            ("What is mAP@50?",
             "Mean average precision at an overlap (IoU) of 0.5. For each class, precision is averaged over all recall "
             "levels, counting a box as correct if it overlaps the true box by at least half; the result is then averaged "
             f"over the four classes. The final model's test mAP@50 is {O['mAP50']:.3f}."),
            ("What is the difference between validation and test data?",
             "Validation data is used during development to choose settings, such as the best epoch or whether to adopt a "
             "change. Test data is kept aside and used only for the final score, so the reported number is not "
             "influenced by choices made while looking at it."),
            ("Why is the model weaker on Indian photos?",
             f"Indian photos are wide dashcam views where damage looks small and far away, and many contain potholes, the "
             f"hardest class. Test mAP@50 is {PC['India']['mAP50']:.2f} for India against "
             f"{PC['China_MotorBike']['mAP50']:.2f} for the close-up Chinese photos."),
            ("Why fine-tune at 640 pixels, and how did you decide to keep it?",
             "Larger input keeps thin cracks visible. Before training finished, I wrote down the rule: keep the new model "
             "only if validation mAP@50–95 rose by at least 0.005. It rose from "
             f"{COMPARE['models']['current']['mAP50_95']:.3f} to {COMPARE['models']['candidate']['mAP50_95']:.3f}, so "
             f"it was kept. Test mAP@50 went from {BASE['overall']['mAP50']:.3f} to {O['mAP50']:.3f}."),
            ("Is the confidence score a probability?",
             "No. It is the model's own score and is not calibrated, so 0.8 does not mean an 80% chance of being right. "
             "The app says this on every result."),
            ("How well does it work on Pakistani roads?",
             f"On 26 new photos from One Unit, Bahawalpur, it flagged {OUF[0]} of {OUF[1]} damaged-road photos and left "
             f"{OUS[1] - OUS[0]} of {OUS[1]} sound ones clean. That is encouraging but narrow evidence: one area, one "
             "afternoon, scored per photo rather than per crack."),
            ("Why not use an even larger input, such as 1,280 pixels?",
             "It was tested under a rule fixed in advance and rejected: validation mAP@50 fell from "
             f"{HIGH['models']['current']['mAP50']:.3f} to {HIGH['models']['candidate']['mAP50']:.3f}, because the model "
             "was trained at 640 pixels."),
        ],
        "numbers": [
            ("Test mAP@50 / mAP@50–95", f"{O['mAP50']:.3f} / {O['mAP50_95']:.3f}"),
            ("Stage 1 → final test mAP@50", f"{BASE['overall']['mAP50']:.3f} → {O['mAP50']:.3f}"),
            ("Test mAP@50 by country", f"China {PC['China_MotorBike']['mAP50']:.2f}, US {PC['United_States']['mAP50']:.2f}, "
                                       f"India {PC['India']['mAP50']:.2f}"),
            ("Pothole recall at confidence 0.25", f"{DET['error_analysis']['per_class']['D40']['recall']:.2f}"),
            ("Speed per photo (GPU / CPU)", f"{BENCH['devices']['cuda:0']['warm_median_ms']} / {BENCH['devices']['cpu']['warm_median_ms']} ms"),
            ("One Unit, Bahawalpur", f"{OUF[0]} of {OUF[1]} damaged flagged; {OUS[1] - OUS[0]} of {OUS[1]} sound clean"),
        ],
    },
}


# ----------------------------------------------------------------------------- helpers
def export_slides(pptx: Path, out: Path) -> list[Path]:
    """Export each slide as a PNG through PowerPoint (the same renderer the presentation will use)."""
    out.mkdir(parents=True, exist_ok=True)
    ps = (f"$p=New-Object -ComObject PowerPoint.Application; $x=$p.Presentations.Open('{pptx}',-1,0,0); "
          f"$i=1; foreach ($s in $x.Slides) {{ $s.Export('{out}\\slide' + $i.ToString('00') + '.png','PNG',1600,900); $i++ }}; "
          "$x.Close(); try { $p.Quit() } catch {}")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return sorted(out.glob("slide*.png"))


def shade(cell, fill: str) -> None:
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"), shd.set(qn("w:color"), "auto"), shd.set(qn("w:fill"), fill)
    pr.append(shd)


def build(stem: str, spec: dict) -> Path:
    pptx = SUBJ / f"{stem}.pptx"
    deck = Presentation(str(pptx))
    with tempfile.TemporaryDirectory() as tmp:
        images = export_slides(pptx, Path(tmp))
        doc = Document()
        sec = doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.2)
        st = doc.styles
        st["Normal"].font.name, st["Normal"].font.size = "Calibri", Pt(11)
        st["Normal"].paragraph_format.space_after = Pt(6)
        for lvl, size in ((1, 16), (2, 13)):
            h = st[f"Heading {lvl}"]
            h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x1F, 0x3A, 0x5F)
            h.paragraph_format.keep_with_next = True

        t = doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = t.add_run(f"Road Inspection AI\n{spec['title']}: Presenter's Guide")
        r.bold, r.font.size = True, Pt(20)
        sub = doc.add_paragraph("Ismail Karim Khan · Data Science, The Islamia University of Bahawalpur")
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph(spec["intro"])
        doc.add_heading("How to use this guide", 1)
        for line in ("Animations: pictures, charts, tables and big numbers fade in by themselves when a slide opens. Numbered "
                     "cards and bullet points appear one per click (mouse click, Space, Enter or the right arrow key), so "
                     "you can explain each point before showing the next. When everything on a slide is showing, the next "
                     "click moves to the next slide.",
                     "Each slide is shown with what to say about it. The same text is in the presentation's speaker notes.",
                     "Speak in your own words; the notes are a guide, not a script to read aloud.",
                     "Allow about one minute per slide: the presentation takes roughly "
                     f"{len(images)}–{len(images) + 3} minutes, plus questions.",
                     "The last sections list likely questions with answers, and the key numbers to remember.",
                     "All numbers come from the project's result files and match the report."):
            doc.add_paragraph(line, style="List Bullet")

        doc.add_heading("Slide by slide", 1)
        for i, (slide, img) in enumerate(zip(deck.slides, images), 1):
            title = next((sh.text_frame.text for sh in slide.shapes if sh.is_placeholder
                          and sh.placeholder_format.type == PP_PLACEHOLDER.TITLE), f"Slide {i}")
            h = doc.add_heading(f"Slide {i}: {title.replace(chr(11), ' ')}", 2)
            if i > 1:
                h.paragraph_format.page_break_before = i % 2 == 0
            doc.add_picture(str(img), width=Cm(15.5))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
            p = doc.add_paragraph()
            p.add_run("What to say: ").bold = True
            p.add_run(notes)

        doc.add_heading("Questions your teacher may ask", 1).paragraph_format.page_break_before = True
        for q, a in spec["qa"]:
            p = doc.add_paragraph()
            p.add_run(q).bold = True
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(2)
            doc.add_paragraph(a)

        doc.add_heading("Key numbers to remember", 1).paragraph_format.keep_with_next = True
        tab = doc.add_table(rows=1, cols=2)
        tab.style, tab.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
        for c, txt in zip(tab.rows[0].cells, ("Measure", "Value")):
            c.text = ""
            c.paragraphs[0].add_run(txt).bold = True
            shade(c, "E8EEF6")
        for k, v in spec["numbers"]:
            row = tab.add_row().cells
            row[0].text, row[1].text = k, v
        for k, row in enumerate(tab.rows):
            row.cells[0].width, row.cells[1].width = Cm(8.5), Cm(8)
            for c in row.cells:   # keep the whole table on one page
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = k < len(tab.rows) - 1

        doc.add_heading("Honest limits to mention", 1)
        for line in ("The system is a screening aid, not an engineering assessment: it gives no physical size, severity, "
                     "road age or structural safety.",
                     "Confidence scores are not calibrated probabilities.",
                     f"Performance on Pakistani roads was measured in one area only (One Unit, Bahawalpur, 26 photos), "
                     "scored per photo.",
                     "Potholes are the weakest class."):
            doc.add_paragraph(line, style="List Bullet")

        out = SUBJ / f"{stem}_Guide.docx"
        doc.save(str(out))
    return out


def main() -> int:
    for stem, spec in DECKS.items():
        print("Saved", build(stem, spec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
