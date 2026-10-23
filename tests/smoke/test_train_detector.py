"""Real (tiny) YOLO training run on CPU. Run with: pytest -m smoke"""

import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")

from src.detection.train import TrainSettings, train  # noqa: E402

pytestmark = pytest.mark.smoke


def _tiny_dataset(root):
    rng = np.random.default_rng(0)
    for split, n in (("train", 8), ("val", 4)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            img = np.full((128, 128, 3), 140, np.uint8)
            img = cv2.add(img, rng.integers(0, 20, img.shape, dtype=np.uint8))
            cv2.circle(img, (64, 64), 20, (30, 30, 30), -1)  # dark "pothole"
            cv2.imwrite(str(root / "images" / split / f"{split}_{i}.jpg"), img)
            (root / "labels" / split / f"{split}_{i}.txt").write_text("3 0.5 0.5 0.33 0.33\n")
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names: {0: D00, 1: D10, 2: D20, 3: D40}\n", encoding="utf-8")
    return root / "data.yaml"


def test_one_epoch_cpu_training_produces_weights(tmp_path):
    data = _tiny_dataset(tmp_path / "ds")
    s = TrainSettings(data_yaml=data, model="yolo11n.yaml", imgsz=128, batch=4, epochs=1,
                      workers=0, device="cpu", name="smoke")
    run = train(s, tmp_path / "runs")
    assert (run / "weights" / "last.pt").is_file()
    assert (run / "results.csv").is_file()
    assert (run / "run_info.json").is_file()


class _SimulatedCrash(RuntimeError):
    pass


def test_resume_continues_an_interrupted_run(tmp_path):
    """Crash a real 2-epoch run after epoch 1 (checkpoint already saved), then resume it."""
    import pandas as pd
    from ultralytics import YOLO

    from src.detection.train import resume, ultralytics_args

    data = _tiny_dataset(tmp_path / "ds")
    s = TrainSettings(data_yaml=data, model="yolo11n.yaml", imgsz=128, batch=4, epochs=2,
                      workers=0, device="cpu", name="interrupted")
    model = YOLO(s.model)

    def crash(trainer):
        raise _SimulatedCrash("power cut")

    model.add_callback("on_fit_epoch_end", crash)  # runs after last.pt is written
    with pytest.raises(_SimulatedCrash):
        model.train(**ultralytics_args(s, tmp_path / "runs", "cpu"))

    run = tmp_path / "runs" / "interrupted"
    assert len(pd.read_csv(run / "results.csv")) == 1        # only epoch 1 finished
    resume(run)
    assert len(pd.read_csv(run / "results.csv")) == 2        # epoch 2 completed after resume
    assert "resumed run finished" in (run / "resume_log.txt").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resume(tmp_path / "nothing")
