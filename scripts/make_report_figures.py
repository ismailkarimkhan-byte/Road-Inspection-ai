"""Generate report figures from saved project data (no hard-coded results).

Usage:  .venv\\Scripts\\python.exe scripts\\make_report_figures.py
Writes PNGs (200 dpi) to docs/report/figures/ and copies existing result images there.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402

# Validated categorical slots 1-4 (dataviz reference palette, light mode; all checks pass,
# contrast WARN for slots 3-4 → every bar carries a direct value label).
CLASS_COLORS = {"D00": "#2a78d6", "D10": "#eb6834", "D20": "#1baf7a", "D40": "#eda100"}
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
NEUTRAL = "#9a9893"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
})


def bar_labels(ax, bars, fmt="{:,.0f}", size=8):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=TEXT)


def grouped(ax, groups, series, values, colors, fmt="{:,.0f}"):
    """values[s][g]; bars with a 2px-equivalent gap between neighbours."""
    n = len(series)
    width = 0.8 / n
    for i, s in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, [values[s][g] for g in groups], width * 0.92, color=colors[s], label=s,
                      edgecolor=SURFACE, linewidth=0.8)
        bar_labels(ax, bars, fmt)
    ax.set_xticks(range(len(groups)), groups)


def fig_class_counts(cfg, out: Path) -> None:
    countries = ["India", "China_MotorBike", "United_States"]
    data = {c: json.loads((cfg.path("outputs") / "dataset_inspection" / f"{c}.json").read_text())["boxes_per_label"]
            for c in countries}
    codes = list(CLASS_COLORS)
    values = {k: {c: data[c].get(k, 0) for c in countries} for k in codes}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    grouped(ax, countries, codes, values, CLASS_COLORS)
    ax.set_ylabel("Annotated boxes")
    ax.set_title("Damage instances per country (RDD2022 train folders, kept classes)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9,
              labels=[f"{k} {n}" for k, n in zip(codes, ["longitudinal", "transverse", "alligator", "pothole"])])
    ax.set_ylim(0, max(max(v.values()) for v in values.values()) * 1.18)
    fig.tight_layout()
    fig.savefig(out / "fig_class_counts_per_country.png")
    plt.close(fig)


def fig_split_counts(cfg, out: Path) -> None:
    s = json.loads((cfg.path("data_processed") / "rdd_combined_v1" / "summary.json").read_text())["splits"]
    splits = ["train", "val", "test"]
    codes = list(CLASS_COLORS)
    values = {k: {sp: s[sp]["instances"][k] for sp in splits} for k in codes}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    grouped(ax, splits, codes, values, CLASS_COLORS)
    ax.set_ylabel("Annotated boxes")
    ax.set_title("Instances per split in rdd_combined_v1 (leakage-aware 70/15/15)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=9)
    ax.set_ylim(0, max(max(v.values()) for v in values.values()) * 1.18)
    fig.tight_layout()
    fig.savefig(out / "fig_instances_per_split.png")
    plt.close(fig)


def fig_svm_f1(cfg, out: Path) -> None:
    runs = cfg.path("models") / "hog_svm"
    india = json.loads(sorted(runs.glob("rdd_india_v2_*"))[-1].joinpath("metrics.json").read_text())["test"]["per_class"]
    comb = json.loads(sorted(runs.glob("rdd_combined_v1_*"))[-1].joinpath("metrics.json").read_text())["test"]["per_class"]
    labels = ["background", "D00", "D10", "D20", "D40"]
    values = {"India-only model (India test)": {l: india[l]["f1-score"] for l in labels},
              "Combined model (combined test)": {l: comb[l]["f1-score"] for l in labels}}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    grouped(ax, labels, list(values), values,
            {"India-only model (India test)": NEUTRAL, "Combined model (combined test)": CLASS_COLORS["D00"]}, fmt="{:.2f}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score (test)")
    ax.set_title("HOG + linear SVM patch classifier: F1 per class", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.text(0.01, 0.01, "Different test sets: compare within a model, not across. See per-country table.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_hog_svm_f1.png")
    plt.close(fig)


def fig_architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#eef4fc", edge="#2a78d6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=TEXT, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=MUTED, linewidth=1))

    ax.text(1, 50, "Offline pipeline (scripts/, run explicitly)", fontsize=9.5, color=TEXT, weight="bold")
    xs = [1, 21, 41, 61, 81]
    labels = ["RDD2022 on figshare\n(13 GB zip)\nrange-request download",
              "data/raw\nPascal VOC XML\n+ JPG",
              "data/processed\nVOC → YOLO labels,\ndHash groups,\nleakage-aware split",
              "Training\nHOG+SVM (CPU)\nYOLO11n transfer learning",
              "Evaluation (test, once)\n+ deploy best.pt\nwith manifest"]
    for x, t in zip(xs, labels):
        box(x, 34, 17, 12, t)
    for a, b in zip(xs, xs[1:]):
        arrow(a + 17.8, 40, b - 0.8, 40)

    ax.text(1, 27, "Streamlit application (never trains)", fontsize=9.5, color=TEXT, weight="bold")
    app = [(1, "Upload photo\nvalidate & decode"), (21, "YOLO inference\nCPU/GPU, warm-up"),
           (41, "Boxes, classes,\nconfidence, counts"), (61, "Save inspection\nfiles + SQLite"),
           (81, "Reports\nHTML / CSV")]
    for x, t in app:
        box(x, 11, 17, 12, t, fill="#fdf0ea", edge="#eb6834")
    for (a, _), (b, _) in zip(app, app[1:]):
        arrow(a + 17.8, 17, b - 0.8, 17)
    arrow(89.5, 33.2, 29.5, 23.8)
    ax.text(72, 30.6, "deployed model (best.pt)", fontsize=7.5, color=MUTED, ha="left",
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
    box(1, 0.5, 37, 6.5, "Image-processing lab (OpenCV, 12 operations)", fill="#f4f4f2", edge=NEUTRAL)
    box(41, 0.5, 57, 6.5, "Model evaluation page (reads saved metrics files) · Model & limitations page",
        fill="#f4f4f2", edge=NEUTRAL)
    fig.tight_layout()
    fig.savefig(out / "fig_architecture.png")
    plt.close(fig)


BASE_RUN = "combined_v1_yolo11n_512_cpu_e20"   # stage 1: 512 px
DET_RUN = "finetune_640_e10"                   # stage 2: 640 px (deployed)


def fig_detector_per_country(cfg, out: Path) -> None:
    ev_path = cfg.path("models") / "detector" / "runs" / DET_RUN / "test_evaluation.json"
    if not ev_path.is_file():
        return
    ev = json.loads(ev_path.read_text())
    countries = ["China_MotorBike", "United_States", "India"]
    codes = list(CLASS_COLORS)
    values = {k: {c: ev["per_country"][c]["per_class"].get(k, {}).get("mAP50", 0.0) for c in countries} for k in codes}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    grouped(ax, countries, codes, values, CLASS_COLORS, fmt="{:.2f}")
    for i, c in enumerate(countries):
        ax.annotate(f"all classes: {ev['per_country'][c]['mAP50']:.2f}", (i, 0.93), ha="center", fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mAP@50 (test)")
    ax.set_title("YOLO11n test mAP@50 per country and class", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=9)
    fig.text(0.01, 0.01, "India D10 (7 boxes) and US D40 (12 boxes) have too few test instances to be reliable.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_detector_per_country.png")
    plt.close(fig)


def fig_training_curve(cfg, out: Path) -> None:
    import pandas as pd
    runs = cfg.path("models") / "detector" / "runs"
    base, ft = pd.read_csv(runs / BASE_RUN / "results.csv"), pd.read_csv(runs / DET_RUN / "results.csv")
    for df in (base, ft):
        df.columns = [c.strip() for c in df.columns]
    n_base = int(base["epoch"].max())
    ft["epoch"] += n_base
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for col, label, color in (("metrics/mAP50(B)", "mAP@50", CLASS_COLORS["D00"]),
                              ("metrics/mAP50-95(B)", "mAP@50–95", CLASS_COLORS["D10"])):
        for i, df in enumerate((base, ft)):
            ax.plot(df["epoch"], df[col], color=color, linewidth=2, marker="o", markersize=3.5, label=label if i == 0 else None)
            ax.annotate(f"{df[col].iloc[-1]:.3f}", (df["epoch"].iloc[-1], df[col].iloc[-1]), xytext=(6, -3),
                        textcoords="offset points", fontsize=8.5, color=TEXT)
    ax.axvline(n_base + 0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("512 px", (n_base + 0.2, 0.02), ha="right", fontsize=8.5, color=MUTED)
    ax.annotate("640 px", (n_base + 0.8, 0.02), ha="left", fontsize=8.5, color=MUTED)
    ax.set_xlabel("Epoch (stage 2 continues the numbering)")
    ax.set_ylabel("Validation score")
    ax.set_xticks(range(5, int(ft["epoch"].max()) + 1, 5))
    ax.set_xlim(0.5, ft["epoch"].max() + 2.5)
    ax.set_ylim(0, 0.7)
    ax.set_title("YOLO11n validation mAP in two training stages (CPU)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_detector_training_curve.png")
    plt.close(fig)


def copy_existing(cfg, out: Path) -> list[str]:
    svm = sorted((cfg.path("models") / "hog_svm").glob("rdd_combined_v1_*"))[-1]
    src = {
        "fig_label_check.jpg": cfg.path("outputs") / "label_checks" / "rdd_india_v2_train.jpg",
        "fig_dhash_pairs_64bit.jpg": cfg.path("outputs") / "dataset_inspection" / "dhash_pairs.jpg",
        "fig_dhash16_pairs.jpg": cfg.path("outputs") / "dataset_inspection" / "dhash16_pairs.jpg",
        "fig_same_location_groups.jpg": cfg.path("outputs") / "dataset_inspection" / "combined_groups_check.jpg",
        "fig_processing_crack_edges.jpg": cfg.path("outputs") / "processing" / "India_006668_crack_edges.jpg",
        "fig_processing_dark_regions.jpg": cfg.path("outputs") / "processing" / "India_008468_dark_regions.jpg",
        "fig_hog_svm_confusion.png": svm / "confusion_matrix.png",
        "fig_hog_svm_errors.jpg": svm / "misclassified_test_patches.jpg",
    }
    det = cfg.path("models") / "detector" / "runs" / DET_RUN / "test_eval"
    src.update({
        "fig_detector_pr_curve.png": det / "all" / "BoxPR_curve.png",
        "fig_detector_confusion.png": det / "all" / "confusion_matrix_normalized.png",
        "fig_detector_false_alarms.jpg": det / "errors" / "most_confident_false_alarms.jpg",
        "fig_detector_missed.jpg": det / "errors" / "most_missed_damage.jpg",
        "fig_detector_val_examples.jpg": det / "all" / "val_batch0_pred.jpg",
        # The user's informal test photo has unknown provenance: never copied into the report.
    })
    missing = []
    for name, p in src.items():
        if p.is_file():
            shutil.copy2(p, out / name)
        else:
            missing.append(str(p))
    return missing


def main() -> int:
    cfg = load_config()
    out = cfg.root / "docs" / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_class_counts(cfg, out)
    fig_split_counts(cfg, out)
    fig_svm_f1(cfg, out)
    fig_architecture(out)
    fig_detector_per_country(cfg, out)
    fig_training_curve(cfg, out)
    missing = copy_existing(cfg, out)
    print("Figures:", sorted(p.name for p in out.iterdir()))
    if missing:
        print("MISSING sources:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
