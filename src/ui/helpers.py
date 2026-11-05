"""Streamlit-independent helpers used by the app pages (unit-testable)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.config import Config


@dataclass(frozen=True)
class WeightsOption:
    path: Path
    label: str
    is_trial: bool


def available_weights(cfg: Config) -> list[WeightsOption]:
    """Configured weights first (if present), then best.pt of every training run, newest first.

    Runs whose name starts with ``trial`` are short timing trials and are flagged.
    """
    options: list[WeightsOption] = []
    default = (cfg.root / cfg.section("detection")["weights"]).resolve()
    if default.is_file():
        options.append(WeightsOption(default, f"Deployed model ({default.name})", False))
    runs = cfg.path("models") / "detector" / "runs"
    if runs.is_dir():
        found = sorted(runs.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in found:
            name = p.parent.parent.name
            trial = name.startswith("trial")
            options.append(WeightsOption(p.resolve(), f"Run: {name}" + (" (timing trial, not for use)" if trial else ""), trial))
    return options


def weights_imgsz(path: Path, default: int) -> int:
    """Input size a run's weights were trained at (from its args.yaml); deployed weights use ``default``."""
    args = load_yaml_or_none(Path(path).parent.parent / "args.yaml")
    return int(args["imgsz"]) if args and "imgsz" in args else default


def load_yaml_or_none(path: Path) -> dict | None:
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None


def runs_deployed_first(cfg: Config) -> list[Path]:
    """Training run folders (no timing trials): the deployed model's run first, then newest first."""
    runs = cfg.path("models") / "detector" / "runs"
    if not runs.is_dir():
        return []
    dirs = sorted([d for d in runs.glob("*") if d.is_dir() and not d.name.startswith("trial")],
                  key=lambda d: d.stat().st_mtime, reverse=True)
    deployed = load_json(cfg.path("models") / "detector" / "deployed.json") or {}
    name = Path(deployed.get("source_run", "")).name
    return sorted(dirs, key=lambda d: d.name != name)   # stable: keeps newest-first for the rest


def latest_dir(parent: Path, prefix: str = "") -> Path | None:
    """Most recently modified subfolder of ``parent`` whose name starts with ``prefix``."""
    if not parent.is_dir():
        return None
    dirs = [d for d in parent.iterdir() if d.is_dir() and d.name.startswith(prefix)]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def load_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def per_class_table(metrics: dict, labels: list[str]) -> pd.DataFrame:
    """HOG+SVM metrics.json → per-class table."""
    pc = metrics["test"]["per_class"]
    rows = [{"Class": k, "Precision": pc[k]["precision"], "Recall": pc[k]["recall"],
             "F1": pc[k]["f1-score"], "Support": int(pc[k]["support"])} for k in labels if k in pc]
    return pd.DataFrame(rows)


def counts_table(counts: dict[str, int], class_names: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame([{"Code": c, "Category": class_names.get(c, c), "Count": n} for c, n in counts.items()])


def detections_table(dets) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": i, "Code": d.class_code, "Category": d.class_name, "Confidence": round(d.confidence, 3),
        "x1": round(d.x1), "y1": round(d.y1), "x2": round(d.x2), "y2": round(d.y2),
        "Width px": round(d.x2 - d.x1), "Height px": round(d.y2 - d.y1)} for i, d in enumerate(dets, 1)])


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def yolo_results_summary(run_dir: Path) -> dict | None:
    """Final-epoch validation metrics from an Ultralytics results.csv, if present."""
    csv_path = Path(run_dir) / "results.csv"
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return None
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    return {
        "epochs_completed": int(df["epoch"].max()),
        "best_epoch": int(best["epoch"]),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"]),
        "history": df,
    }
