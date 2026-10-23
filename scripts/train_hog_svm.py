"""Train and evaluate the HOG + linear SVM patch-classification baseline.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_hog_svm.py --dataset rdd_combined_v1
Steps: build (or load cached) patches → choose C on the validation split by
macro-F1 → evaluate once on the test split → save model, metrics and figures.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.ml.dataset import build_patch_set, load_patch_set, save_patch_set  # noqa: E402
from src.ml.hog_svm import HogParams, SavedClassifier, build_model  # noqa: E402
from src.ml.patches import BACKGROUND  # noqa: E402


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Row-normalised (recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_gallery(ps, pred, manifest_csv: Path, path: Path, n: int = 24, size: int = 96) -> None:
    """Grid of misclassified test patches labelled 'true → predicted'."""
    import csv
    sources = {r["key"]: r["source"] for r in csv.DictReader(open(manifest_csv, encoding="utf-8"))}
    test_idx = np.nonzero(ps.splits == "test")[0]
    wrong = [i for i, p in zip(test_idx, pred) if ps.labels[i] != p]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(wrong), size=min(n, len(wrong)), replace=False) if wrong else []
    tiles = []
    from src.ml.patches import PatchSpec, extract
    pred_by_idx = dict(zip(test_idx, pred))
    for k in pick:
        i = wrong[k]
        img = cv2.imdecode(np.fromfile(sources[str(ps.keys[i])], np.uint8), cv2.IMREAD_COLOR)
        x1, y1, side = ps.boxes[i]
        tile = extract(img, PatchSpec(str(ps.labels[i]), int(x1), int(y1), int(side)), size)
        bar = np.full((18, size, 3), 255, np.uint8)
        cv2.putText(bar, f"{ps.labels[i][:3]}>{pred_by_idx[i][:3]}", (2, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(np.vstack([bar, tile]))
    if not tiles:
        return
    while len(tiles) % 8:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imencode(".jpg", np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))[1].tofile(str(path))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    # India run (2026-10-23): best C was the smallest tried (0.001) and C=1 took 16 min
    # while scoring worst, so the default grid now extends lower and stops at 0.01.
    ap.add_argument("--C", type=float, nargs="+", default=[0.0001, 0.0003, 0.001, 0.003, 0.01])
    ap.add_argument("--background-per-image", type=int, default=1)
    ap.add_argument("--rebuild", action="store_true", help="re-extract patches even if cached")
    args = ap.parse_args()

    cfg = load_config()
    classes = [c.code for c in cfg.classes]
    labels_order = [BACKGROUND, *classes]
    ds = cfg.path("data_processed") / args.dataset
    cache = ds / f"hog_patches_bg{args.background_per_image}.npz"
    run_dir = cfg.path("models") / "hog_svm" / f"{args.dataset}_{datetime.now():%Y%m%d_%H%M}"
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if cache.exists() and not args.rebuild:
        ps = load_patch_set(cache)
        patch_summary = json.loads((ds / "hog_patches_summary.json").read_text(encoding="utf-8"))
        print(f"Loaded cached patches {cache}", flush=True)
    else:
        print("Extracting patches and HOG features ...", flush=True)
        ps, patch_summary = build_patch_set(ds / "manifest.csv", classes, HogParams(),
                                            background_per_image=args.background_per_image)
        save_patch_set(ps, cache)
        (ds / "hog_patches_summary.json").write_text(json.dumps(patch_summary, indent=2), encoding="utf-8")
    t_feat = time.time() - t0
    print(json.dumps(patch_summary["per_split"], indent=2), flush=True)

    xtr, ytr = ps.subset("train")
    xva, yva = ps.subset("val")
    xte, yte = ps.subset("test")

    search = {}
    for C in args.C:
        t = time.time()
        m = build_model(C=C).fit(xtr, ytr)
        search[C] = {"val_macro_f1": round(float(f1_score(yva, m.predict(xva), average="macro")), 4),
                     "fit_seconds": round(time.time() - t, 1)}
        print(f"C={C}: val macro-F1 {search[C]['val_macro_f1']} ({search[C]['fit_seconds']} s)", flush=True)
    best_C = max(search, key=lambda c: search[c]["val_macro_f1"])
    if best_C in (min(args.C), max(args.C)):
        print(f"WARNING: best C={best_C} is at the edge of the search grid; the optimum may lie outside it.",
              flush=True)

    t = time.time()
    model = build_model(C=best_C).fit(xtr, ytr)
    fit_s = time.time() - t
    t = time.time()
    pred = model.predict(xte)
    infer_ms = (time.time() - t) / max(len(xte), 1) * 1000

    report = classification_report(yte, pred, labels=labels_order, output_dict=True, zero_division=0)
    cm = confusion_matrix(yte, pred, labels=labels_order)
    metrics = {
        "task": "5-way patch classification (NOT object detection)",
        "dataset": args.dataset,
        "best_C": best_C,
        "C_search_on_val": search,
        "test": {
            "patches": int(len(yte)),
            "accuracy": round(float(report["accuracy"]), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_class": {k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score", "support")}
                          for k, v in report.items() if k in labels_order},
            "confusion_matrix": {"labels": labels_order, "matrix": cm.tolist()},
        },
        "val_macro_f1_at_best_C": search[best_C]["val_macro_f1"],
        "timing": {"feature_extraction_s": round(t_feat, 1), "final_fit_s": round(fit_s, 1),
                   "hog+svm_predict_ms_per_patch_excl_hog": round(infer_ms, 4)},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "cpu": platform.processor()},
        "patch_summary": patch_summary,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion(cm, labels_order, run_dir / "confusion_matrix.png",
                   f"HOG+SVM test confusion (C={best_C})")
    error_gallery(ps, pred, ds / "manifest.csv", run_dir / "misclassified_test_patches.jpg")
    SavedClassifier(model, labels_order, HogParams(),
                    {"dataset": args.dataset, "C": best_C, "trained": datetime.now().isoformat(timespec="seconds"),
                     "test_macro_f1": metrics["test"]["macro_f1"]}).save(run_dir)

    print(classification_report(yte, pred, labels=labels_order, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):", labels_order)
    print(cm)
    print(f"Saved model and results to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
