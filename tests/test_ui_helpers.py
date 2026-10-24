import os
import time

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.detection.inference import Detection
from src.ui.helpers import (
    available_weights,
    bgr_to_rgb,
    counts_table,
    detections_table,
    latest_dir,
    load_json,
    per_class_table,
    yolo_results_summary,
)


def _cfg(root):
    return Config(raw=load_config().raw, root=root)


def test_available_weights_orders_and_flags_trials(tmp_path):
    runs = tmp_path / "models" / "detector" / "runs"
    for i, name in enumerate(["trial_cpu", "full_run"]):
        w = runs / name / "weights" / "best.pt"
        w.parent.mkdir(parents=True)
        w.write_bytes(b"x")
        os.utime(w, (time.time() + i, time.time() + i))
    opts = available_weights(_cfg(tmp_path))
    assert [o.path.parent.parent.name for o in opts] == ["full_run", "trial_cpu"]
    assert [o.is_trial for o in opts] == [False, True]

    deployed = tmp_path / "models" / "detector" / "best.pt"
    deployed.write_bytes(b"y")
    assert available_weights(_cfg(tmp_path))[0].label.startswith("Deployed")


def test_available_weights_empty(tmp_path):
    assert available_weights(_cfg(tmp_path)) == []


def test_latest_dir_and_load_json(tmp_path):
    assert latest_dir(tmp_path / "nope") is None
    a, b = tmp_path / "rdd_a", tmp_path / "rdd_b"
    a.mkdir(); b.mkdir(); (tmp_path / "other").mkdir()
    os.utime(a, (time.time() + 10, time.time() + 10))
    assert latest_dir(tmp_path, "rdd_") == a
    (tmp_path / "m.json").write_text('{"x": 1}', encoding="utf-8")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert load_json(tmp_path / "m.json") == {"x": 1}
    assert load_json(tmp_path / "bad.json") is None and load_json(tmp_path / "none.json") is None


def test_tables():
    metrics = {"test": {"per_class": {"D00": {"precision": .5, "recall": .6, "f1-score": .55, "support": 10.0}}}}
    t = per_class_table(metrics, ["background", "D00"])
    assert list(t["Class"]) == ["D00"] and t.loc[0, "Support"] == 10
    assert counts_table({"D00": 2, "D40": 0}, {"D00": "Longitudinal crack"})["Count"].tolist() == [2, 0]
    dt = detections_table([Detection("D40", "Pothole", 0.876, 1.2, 2, 11, 22)])
    assert dt.loc[0, "Width px"] == 10 and dt.loc[0, "Confidence"] == 0.876
    assert detections_table([]).empty


def test_bgr_to_rgb():
    img = np.zeros((2, 2, 3), np.uint8)
    img[..., 0] = 255  # blue in BGR
    assert bgr_to_rgb(img)[0, 0, 2] == 255
    assert bgr_to_rgb(np.zeros((2, 2), np.uint8)).shape == (2, 2, 3)


def test_yolo_results_summary(tmp_path):
    assert yolo_results_summary(tmp_path) is None
    pd.DataFrame({"epoch": [1, 2, 3], "metrics/precision(B)": [.1, .5, .4], "metrics/recall(B)": [.1, .3, .35],
                  "metrics/mAP50(B)": [.05, .3, .28], "metrics/mAP50-95(B)": [.02, .15, .14]}
                 ).to_csv(tmp_path / "results.csv", index=False)
    s = yolo_results_summary(tmp_path)
    assert s["epochs_completed"] == 3 and s["best_epoch"] == 2 and s["mAP50"] == 0.3
