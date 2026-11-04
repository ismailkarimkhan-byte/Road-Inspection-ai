from pathlib import Path

import pytest

from src.config import load_config
from src.detection.train import TrainSettings, settings_from_config, ultralytics_args


@pytest.fixture
def data_yaml(tmp_path):
    p = tmp_path / "data.yaml"
    p.write_text("path: x\ntrain: images/train\nval: images/val\nnames: {0: D00}\n", encoding="utf-8")
    return p


def test_settings_from_config_uses_defaults_and_overrides(tmp_path, monkeypatch):
    cfg = load_config()
    ds = cfg.path("data_processed") / "unit_test_ds"
    # Point the config at a temporary dataset folder instead of the real data directory.
    monkeypatch.setitem(cfg.raw["paths"], "data_processed", str(tmp_path))
    (tmp_path / "unit_test_ds").mkdir()
    (tmp_path / "unit_test_ds" / "data.yaml").write_text("x: 1\n", encoding="utf-8")
    s = settings_from_config(cfg, "unit_test_ds", epochs=2, imgsz=512)
    assert s.epochs == 2 and s.imgsz == 512
    assert s.batch == cfg.section("training")["batch"]
    assert s.name.startswith("unit_test_ds_yolo11n_512_")
    assert not ds.exists()


def test_missing_yaml_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        TrainSettings(data_yaml=tmp_path / "nope.yaml").validate()


@pytest.mark.parametrize("bad", [{"fraction": 0}, {"fraction": 1.5}, {"imgsz": 500}, {"batch": 0}])
def test_invalid_settings_rejected(data_yaml, bad):
    with pytest.raises(ValueError):
        TrainSettings(data_yaml=data_yaml, **bad).validate()


def test_ultralytics_args_gpu_and_cpu(data_yaml, tmp_path):
    s = TrainSettings(data_yaml=data_yaml, name="run1", fraction=0.1)
    gpu = ultralytics_args(s, tmp_path, "cuda:0")
    assert gpu["device"] == "0" and gpu["amp"] is True and gpu["fraction"] == 0.1
    assert gpu["project"] == str(tmp_path) and gpu["name"] == "run1" and gpu["exist_ok"] is False
    cpu = ultralytics_args(s, tmp_path, "cpu")
    assert cpu["device"] == "cpu" and cpu["amp"] is False   # AMP is GPU-only
    assert gpu["cache"] is False and gpu["deterministic"] is True


def test_fine_tuning_options(data_yaml, tmp_path):
    s = TrainSettings(data_yaml=data_yaml, name="ft", optimizer="AdamW", lr0=0.0003, close_mosaic=5, warmup_epochs=1.0)
    s.validate()
    a = ultralytics_args(s, tmp_path, "cpu")
    assert (a["optimizer"], a["lr0"], a["close_mosaic"], a["warmup_epochs"]) == ("AdamW", 0.0003, 5, 1.0)
    assert "lr0" not in ultralytics_args(TrainSettings(data_yaml=data_yaml, name="x"), tmp_path, "cpu")
    with pytest.raises(ValueError, match="lr0"):
        TrainSettings(data_yaml=data_yaml, lr0=0.001).validate()   # auto optimizer would ignore it


def test_training_is_not_imported_by_app_modules():
    # Importing the training wrapper must not import Ultralytics (keeps app start-up light).
    import sys
    import importlib
    sys.modules.pop("src.detection.train", None)
    before = "ultralytics" in sys.modules
    importlib.import_module("src.detection.train")
    assert ("ultralytics" in sys.modules) == before
