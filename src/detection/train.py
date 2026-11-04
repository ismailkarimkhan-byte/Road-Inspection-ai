"""YOLO transfer-learning wrapper.

Training is only ever started explicitly (scripts/train_detector.py). The
dashboard never trains. All settings come from config/default.yaml and can be
overridden per run; the resolved settings are saved next to the weights.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import Config
from src.detection.device import select_device


@dataclass
class TrainSettings:
    data_yaml: Path
    model: str = "yolo11n.pt"     # COCO-pretrained weights → transfer learning
    imgsz: int = 640
    batch: int = 4
    epochs: int = 30
    workers: int = 2
    seed: int = 42
    fraction: float = 1.0         # share of the *training* images used (timing trials)
    patience: int = 20            # early stopping on validation fitness
    device: str = "auto"
    amp: bool = True
    name: str = ""
    optimizer: str = "auto"       # set with lr0 when fine-tuning an already trained model
    lr0: float | None = None
    close_mosaic: int = 10        # epochs at the end without mosaic augmentation
    warmup_epochs: float = 3.0

    def validate(self) -> None:
        if not self.data_yaml.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {self.data_yaml}")
        if not 0 < self.fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        if self.imgsz % 32:
            raise ValueError("imgsz must be a multiple of 32")
        if self.batch < 1 or self.epochs < 1 or self.workers < 0:
            raise ValueError("batch and epochs must be >= 1, workers >= 0")
        if self.lr0 is not None and self.optimizer == "auto":
            raise ValueError("lr0 is ignored with optimizer='auto'; choose an optimizer as well")


def settings_from_config(cfg: Config, dataset: str, **overrides: Any) -> TrainSettings:
    t = cfg.section("training")
    base = {
        "data_yaml": cfg.path("data_processed") / dataset / "data.yaml",
        "model": t["model"], "imgsz": t["imgsz"], "batch": t["batch"], "epochs": t["epochs"],
        "workers": t["workers"], "seed": t["seed"], "device": cfg.section("device")["preference"],
    }
    base.update({k: v for k, v in overrides.items() if v is not None})
    s = TrainSettings(**base)
    if not s.name:
        s.name = f"{dataset}_{Path(s.model).stem}_{s.imgsz}_{datetime.now():%Y%m%d_%H%M}"
    s.validate()
    return s


def ultralytics_args(s: TrainSettings, project: Path, device: str) -> dict[str, Any]:
    """Keyword arguments passed to ``YOLO.train``."""
    args = {
        "data": str(s.data_yaml), "imgsz": s.imgsz, "batch": s.batch, "epochs": s.epochs,
        "workers": s.workers, "seed": s.seed, "deterministic": True, "fraction": s.fraction,
        "patience": s.patience, "device": device.replace("cuda:", "") if device != "cpu" else "cpu",
        "amp": s.amp and device != "cpu", "cache": False, "project": str(project), "name": s.name,
        "exist_ok": False, "plots": True, "verbose": True,
        "optimizer": s.optimizer, "close_mosaic": s.close_mosaic, "warmup_epochs": s.warmup_epochs,
    }
    if s.lr0 is not None:
        args["lr0"] = s.lr0
    return args


def resume(run_dir: Path) -> Path:
    """Continue an interrupted run from its last checkpoint (same settings, same run folder)."""
    from ultralytics import YOLO

    last = run_dir / "weights" / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {last}")
    YOLO(str(last)).train(resume=True)
    with open(run_dir / "resume_log.txt", "a", encoding="utf-8") as f:
        f.write(f"resumed run finished {datetime.now().isoformat(timespec='seconds')}\n")
    return run_dir


def train(s: TrainSettings, project: Path) -> Path:
    """Run training; return the run directory. Imports Ultralytics lazily."""
    from ultralytics import YOLO

    info = select_device(s.device)
    args = ultralytics_args(s, project, info.device)
    run_dir = project / s.name
    project.mkdir(parents=True, exist_ok=True)

    started = datetime.now()
    model = YOLO(s.model)
    model.train(**args)
    finished = datetime.now()

    import torch
    import ultralytics
    (run_dir / "run_info.json").write_text(json.dumps({
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(s).items()},
        "device": asdict(info),
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "wall_seconds": round((finished - started).total_seconds(), 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__},
    }, indent=2), encoding="utf-8")
    return run_dir
