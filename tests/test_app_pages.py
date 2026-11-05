"""Headless tests of every Streamlit page (streamlit.testing AppTest).

The app is pointed at a temporary config, so the real database and model folders are never touched.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, PROJECT_ROOT

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

PAGES = ["overview", "analyse", "inspections", "reports", "processing_lab", "evaluation", "about"]


@pytest.fixture
def temp_app(tmp_path, monkeypatch):
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["paths"].update({"models": str(tmp_path / "models"), "outputs": str(tmp_path / "outputs"),
                         "database": str(tmp_path / "outputs" / "inspections.db")})
    cfg["detection"]["weights"] = str(tmp_path / "models" / "detector" / "best.pt")
    cfg["detection"]["inspections_dir"] = str(tmp_path / "outputs" / "inspections")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(p))
    monkeypatch.chdir(PROJECT_ROOT)
    return tmp_path


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / f"{page}.py"), default_timeout=60)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(temp_app, page):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, "page should show a title"


def test_real_db_not_touched(temp_app):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    _run("overview")
    assert (temp_app / "outputs" / "inspections.db").is_file()


def test_analyse_without_weights_explains_what_to_do(temp_app):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    at = _run("analyse")
    assert any("No detector weights" in e.value for e in at.error)


def test_evaluation_page_shows_test_results(temp_app):
    import json

    import pandas as pd
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    run = temp_app / "models" / "detector" / "runs" / "full_run"
    run.mkdir(parents=True)
    pd.DataFrame({"epoch": [1, 2], "metrics/precision(B)": [.3, .4], "metrics/recall(B)": [.2, .3],
                  "metrics/mAP50(B)": [.2, .3], "metrics/mAP50-95(B)": [.1, .15]}).to_csv(run / "results.csv", index=False)
    pc = {"D00": {"precision": .5, "recall": .4, "mAP50": .45, "mAP50_95": .2}}
    ea_pc = {"D00": {"tp": 3, "fp": 1, "fn": 2, "precision": .75, "recall": .6, "f1": .667}}
    (run / "test_evaluation.json").write_text(json.dumps({
        "images": 10, "device": {"device": "cpu"},
        "overall": {"precision": .5, "recall": .4, "mAP50": .45, "mAP50_95": .2, "per_class": pc,
                    "speed_ms_per_image": {"inference": 60.0}},
        "per_country": {"India": {"images": 10, "precision": .5, "recall": .4, "mAP50": .45, "mAP50_95": .2}},
        "error_analysis": {"confidence_threshold": .25, "per_class": ea_pc,
                           "class_confusions_gt_to_pred": {"D20->D00": 2}, "galleries": []}}), encoding="utf-8")
    at = _run("evaluation")
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "mAP@50 (test)" in labels and "mAP@50 (val)" in labels


def test_evaluation_page_opens_on_deployed_run_even_if_another_is_newer(temp_app):
    import json
    import os

    import pandas as pd
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    runs = temp_app / "models" / "detector" / "runs"
    for name, mtime in (("deployed_run", 1_000_000), ("newer_run", 2_000_000)):
        (runs / name).mkdir(parents=True)
        pd.DataFrame({"epoch": [1], "metrics/precision(B)": [.3], "metrics/recall(B)": [.2], "metrics/mAP50(B)": [.2],
                      "metrics/mAP50-95(B)": [.1]}).to_csv(runs / name / "results.csv", index=False)
        os.utime(runs / name, (mtime, mtime))
    (runs.parent / "deployed.json").write_text(json.dumps({"source_run": str(runs / "deployed_run")}), encoding="utf-8")
    at = _run("evaluation")
    assert not at.exception, [e.value for e in at.exception]
    assert Path(at.selectbox[0].value).name == "deployed_run"


def test_weights_imgsz_uses_the_run_size_and_falls_back_for_deployed_weights(tmp_path):
    from src.ui.helpers import weights_imgsz
    run = tmp_path / "runs" / "r1"
    (run / "weights").mkdir(parents=True)
    (run / "args.yaml").write_text("imgsz: 512\n", encoding="utf-8")
    assert weights_imgsz(run / "weights" / "best.pt", 640) == 512
    assert weights_imgsz(tmp_path / "detector" / "best.pt", 640) == 640


def test_disclaimer_shown_on_inspection_pages(temp_app):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    for page in ("overview", "analyse"):
        at = _run(page)
        assert any("not a certified engineering assessment" in w.value for w in at.warning), page
