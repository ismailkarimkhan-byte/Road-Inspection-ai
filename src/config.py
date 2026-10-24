"""Configuration loading and path resolution.

All changeable settings live in ``config/default.yaml``. Relative paths in the
``paths`` section are resolved against the project root so the code works no
matter which folder it is launched from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

REQUIRED_SECTIONS = ("paths", "classes", "images", "device", "detection", "training")


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


@dataclass(frozen=True)
class DamageClass:
    index: int
    code: str
    name: str


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    root: Path

    def path(self, key: str) -> Path:
        """Return an absolute path for an entry in the ``paths`` section."""
        try:
            value = self.raw["paths"][key]
        except KeyError as exc:
            raise ConfigError(f"Unknown path key: {key!r}") from exc
        return resolve_path(value, self.root)

    @property
    def classes(self) -> list[DamageClass]:
        return [
            DamageClass(index=i, code=c["code"], name=c["name"])
            for i, c in enumerate(self.raw["classes"])
        ]

    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve ``value`` against ``root`` unless it is already absolute."""
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


CONFIG_ENV_VAR = "ROAD_AI_CONFIG"


def load_config(path: str | Path | None = None, root: Path = PROJECT_ROOT) -> Config:
    """Load and validate a YAML configuration file.

    Precedence: explicit ``path`` → ``ROAD_AI_CONFIG`` environment variable → config/default.yaml.
    (The environment variable lets tests point the app at temporary folders.)
    """
    env = os.environ.get(CONFIG_ENV_VAR)
    cfg_path = Path(path) if path is not None else (Path(env) if env else DEFAULT_CONFIG_PATH)
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration must be a mapping: {cfg_path}")

    missing = [s for s in REQUIRED_SECTIONS if s not in data]
    if missing:
        raise ConfigError(f"Missing config sections: {', '.join(missing)}")

    classes = data["classes"]
    if not classes or not all(isinstance(c, dict) and "code" in c and "name" in c for c in classes):
        raise ConfigError("'classes' must be a non-empty list of {code, name} entries")
    codes = [c["code"] for c in classes]
    if len(set(codes)) != len(codes):
        raise ConfigError("Duplicate class codes in configuration")

    threshold = data["detection"].get("confidence_threshold", 0.25)
    if not 0.0 <= float(threshold) <= 1.0:
        raise ConfigError("detection.confidence_threshold must be between 0 and 1")

    return Config(raw=data, root=root)
