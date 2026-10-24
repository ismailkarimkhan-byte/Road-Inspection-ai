"""Show detector training progress and how to resume it.

Usage:
    .venv\\Scripts\\python.exe scripts\\training_status.py [run folder]
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402


def is_running(run: Path) -> bool:
    """True if a train_detector.py process is running (Windows tasklist / psutil)."""
    try:
        import psutil
        return any("train_detector.py" in " ".join(p.info["cmdline"] or [])
                   for p in psutil.process_iter(["cmdline"]))
    except Exception:
        return False


def main() -> int:
    cfg = load_config()
    runs = cfg.path("models") / "detector" / "runs"
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
        (d for d in runs.iterdir() if d.is_dir() and not d.name.startswith("trial")), key=lambda d: d.stat().st_mtime)
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    total = int(args["epochs"])
    csv = run / "results.csv"
    done = len(pd.read_csv(csv)) if csv.is_file() else 0
    last = run / "weights" / "last.pt"
    running = is_running(run)

    print(f"Run:              {run.name}")
    print(f"Epochs finished:  {done} / {total}")
    if last.is_file():
        print(f"Last checkpoint:  {datetime.fromtimestamp(last.stat().st_mtime):%Y-%m-%d %H:%M} (saved after each epoch)")
    if done and csv.is_file():
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        r = df.iloc[-1]
        print(f"Latest validation: mAP50 {r['metrics/mAP50(B)']:.3f}, mAP50-95 {r['metrics/mAP50-95(B)']:.3f} "
              "(validation only, not the final test result)")
        if "time" in df.columns and done > 0:
            per_epoch_h = float(df['time'].iloc[-1]) / done / 3600
            print(f"Average:          {per_epoch_h * 60:.0f} min per epoch -> about {per_epoch_h * (total - done):.1f} h of "
                  "training left")
    print(f"Training running: {'YES' if running else 'NO'}")
    if done >= total:
        print("\nTraining is COMPLETE. Next: scripts\\evaluate_detector.py --run", run)
    elif not running:
        print("\nTo continue training, run:")
        print(f'  .venv\\Scripts\\python.exe scripts\\train_detector.py --resume "{run}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
