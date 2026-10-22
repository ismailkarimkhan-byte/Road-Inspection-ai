from pathlib import Path

import pytest
import yaml

from src.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ConfigError,
    load_config,
    resolve_path,
)


def test_default_config_loads():
    cfg = load_config()
    assert [c.code for c in cfg.classes] == ["D00", "D10", "D20", "D40"]
    assert [c.index for c in cfg.classes] == [0, 1, 2, 3]
    assert 0.0 <= cfg.section("detection")["confidence_threshold"] <= 1.0


def test_paths_resolve_inside_project_root():
    cfg = load_config()
    db = cfg.path("database")
    assert db.is_absolute()
    assert PROJECT_ROOT in db.parents


def test_absolute_path_is_kept(tmp_path):
    assert resolve_path(tmp_path) == tmp_path


def test_unknown_path_key_raises():
    with pytest.raises(ConfigError):
        load_config().path("does_not_exist")


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def _write(tmp_path: Path, data) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def _valid() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_missing_section_raises(tmp_path):
    data = _valid()
    del data["detection"]
    with pytest.raises(ConfigError, match="detection"):
        load_config(_write(tmp_path, data))


def test_duplicate_class_codes_raise(tmp_path):
    data = _valid()
    data["classes"].append({"code": "D00", "name": "dup"})
    with pytest.raises(ConfigError, match="Duplicate"):
        load_config(_write(tmp_path, data))


def test_threshold_out_of_range_raises(tmp_path):
    data = _valid()
    data["detection"]["confidence_threshold"] = 1.5
    with pytest.raises(ConfigError, match="confidence_threshold"):
        load_config(_write(tmp_path, data))


def test_invalid_yaml_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("paths: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(p)
