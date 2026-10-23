"""Per-country test metrics for a trained HOG+SVM run (error analysis).

Usage:
    .venv\\Scripts\\python.exe scripts\\hog_svm_per_country.py --run models\\hog_svm\\<run> --dataset rdd_combined_v1
Adds per_country.json to the run folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.ml.dataset import load_patch_set  # noqa: E402
from src.ml.hog_svm import SavedClassifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--background-per-image", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config()
    run = Path(args.run)
    clf = SavedClassifier.load(run)
    ps = load_patch_set(cfg.path("data_processed") / args.dataset / f"hog_patches_bg{args.background_per_image}.npz")
    test = ps.splits == "test"
    pred = clf.model.predict(ps.features[test])
    labels, keys = ps.labels[test], ps.keys[test]
    country = np.array([k.rsplit("_", 1)[0] for k in keys])

    out = {}
    for c in sorted(set(country)):
        m = country == c
        rep = classification_report(labels[m], pred[m], labels=clf.classes, output_dict=True, zero_division=0)
        out[c] = {
            "patches": int(m.sum()),
            "accuracy": round(rep["accuracy"], 4),
            "macro_f1_over_present_classes": round(float(np.mean(
                [rep[k]["f1-score"] for k in clf.classes if rep[k]["support"] > 0])), 4),
            "per_class": {k: {"f1": round(rep[k]["f1-score"], 4), "precision": round(rep[k]["precision"], 4),
                              "recall": round(rep[k]["recall"], 4), "support": int(rep[k]["support"])}
                          for k in clf.classes},
        }
        print(f"\n{c}: {out[c]['patches']} patches, accuracy {out[c]['accuracy']}, "
              f"macro-F1 (present classes) {out[c]['macro_f1_over_present_classes']}")
        for k, v in out[c]["per_class"].items():
            print(f"  {k:10s} F1 {v['f1']:.2f}  P {v['precision']:.2f}  R {v['recall']:.2f}  n={v['support']}")
    (run / "per_country.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {run / 'per_country.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
