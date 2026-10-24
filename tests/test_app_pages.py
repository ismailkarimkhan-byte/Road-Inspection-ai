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


def test_disclaimer_shown_on_inspection_pages(temp_app):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    for page in ("overview", "analyse"):
        at = _run(page)
        assert any("not a certified engineering assessment" in w.value for w in at.warning), page
