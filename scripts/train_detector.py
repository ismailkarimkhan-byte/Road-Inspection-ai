"""Train the YOLO road-damage detector (explicitly; never started by the app).

Usage:
    .venv\\Scripts\\python.exe scripts\\train_detector.py --dataset rdd_combined_v1 --epochs 30
    # timing trial on 10 % of training images, 1 epoch:
    .venv\\Scripts\\python.exe scripts\\train_detector.py --dataset rdd_combined_v1 --epochs 1 --fraction 0.1
Runs are written to models/detector/runs/<name>/ (weights/best.pt, results.csv, plots, run_info.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detection.train import resume, settings_from_config, train  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", help="run folder to continue from its last checkpoint")
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--fraction", type=float)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--device")
    ap.add_argument("--name")
    ap.add_argument("--optimizer", help="e.g. AdamW; required with --lr0 (fine-tuning)")
    ap.add_argument("--lr0", type=float)
    ap.add_argument("--close-mosaic", type=int)
    ap.add_argument("--warmup-epochs", type=float)
    a = ap.parse_args()

    if a.resume:
        print(f"Run saved to {resume(Path(a.resume))}")
        return 0
    if not a.dataset:
        ap.error("--dataset is required unless --resume is given")

    cfg = load_config()
    s = settings_from_config(cfg, a.dataset, model=a.model, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                             workers=a.workers, fraction=a.fraction, patience=a.patience,
                             device=a.device, name=a.name, optimizer=a.optimizer, lr0=a.lr0,
                             close_mosaic=a.close_mosaic, warmup_epochs=a.warmup_epochs)
    run_dir = train(s, cfg.path("models") / "detector" / "runs")
    print(f"Run saved to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
