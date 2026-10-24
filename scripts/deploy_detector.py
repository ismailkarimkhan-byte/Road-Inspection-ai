"""Make an evaluated training run the app's default detector.

Usage:
    .venv\\Scripts\\python.exe scripts\\deploy_detector.py --run models\\detector\\runs\\<run>

Copies <run>/weights/best.pt to the configured detection.weights path and
writes deployed.json next to it (source run, hash, test metrics). A previously
deployed model is kept as best_<timestamp>.pt, never overwritten. Refuses runs
without a full (non-partial) test evaluation unless --allow-unevaluated is given.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detection.inference import file_sha256  # noqa: E402


def deploy(run: Path, target: Path, allow_unevaluated: bool = False, now: datetime | None = None) -> dict:
    run, now = Path(run).resolve(), now or datetime.now()
    weights = run / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"No weights at {weights}")
    eval_path = run / "test_evaluation.json"
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else None
    if evaluation is None and not allow_unevaluated:
        raise RuntimeError(f"{run.name} has no full test evaluation; run scripts/evaluate_detector.py first")

    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.exists():
        backup = target.with_name(f"{target.stem}_{now:%Y%m%d_%H%M%S}{target.suffix}")
        shutil.move(str(target), backup)
    shutil.copy2(weights, target)
    digest = file_sha256(target)
    if digest != file_sha256(weights):
        raise IOError("Copied weights do not match the source")
    manifest = {
        "deployed": now.isoformat(timespec="seconds"),
        "source_run": str(run), "source_weights": str(weights), "sha256": digest,
        "version": f"{target.stem}-{digest[:12]}",
        "previous_model_backup": str(backup) if backup else None,
        "test_overall": evaluation["overall"] if evaluation else None,
        "evaluated": evaluation is not None,
    }
    (target.parent / "deployed.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--allow-unevaluated", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    target = (cfg.root / cfg.section("detection")["weights"]).resolve()
    m = deploy(Path(args.run), target, args.allow_unevaluated)
    print(json.dumps({k: v for k, v in m.items() if k != "test_overall"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
