import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("deploy_detector",
                                              Path(__file__).resolve().parent.parent / "scripts" / "deploy_detector.py")
deploy_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy_mod)
deploy = deploy_mod.deploy


def _run(tmp_path, name="run1", content=b"weights-1", evaluated=True):
    run = tmp_path / "runs" / name
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(content)
    if evaluated:
        (run / "test_evaluation.json").write_text(json.dumps({"overall": {"mAP50": 0.4}}), encoding="utf-8")
    return run


def test_deploy_copies_and_writes_manifest(tmp_path):
    target = tmp_path / "models" / "detector" / "best.pt"
    m = deploy(_run(tmp_path), target)
    assert target.read_bytes() == b"weights-1"
    manifest = json.loads((target.parent / "deployed.json").read_text(encoding="utf-8"))
    assert manifest["evaluated"] and manifest["test_overall"] == {"mAP50": 0.4}
    assert manifest["version"] == m["version"] and manifest["previous_model_backup"] is None


def test_previous_model_is_backed_up_not_overwritten(tmp_path):
    target = tmp_path / "best.pt"
    deploy(_run(tmp_path, "a", b"old"), target, now=datetime(2026, 11, 1, 10, 0, 0))
    m = deploy(_run(tmp_path, "b", b"new"), target, now=datetime(2026, 11, 2, 10, 0, 0))
    assert target.read_bytes() == b"new"
    assert Path(m["previous_model_backup"]).read_bytes() == b"old"


def test_refuses_unevaluated_run(tmp_path):
    with pytest.raises(RuntimeError, match="no full test evaluation"):
        deploy(_run(tmp_path, evaluated=False), tmp_path / "best.pt")
    m = deploy(_run(tmp_path, "x", evaluated=False), tmp_path / "best.pt", allow_unevaluated=True)
    assert m["evaluated"] is False


def test_partial_evaluation_does_not_count(tmp_path):
    run = _run(tmp_path, evaluated=False)
    (run / "test_evaluation_partial.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        deploy(run, tmp_path / "best.pt")


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        deploy(tmp_path / "nothing", tmp_path / "best.pt")
