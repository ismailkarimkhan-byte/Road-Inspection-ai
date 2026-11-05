"""Cached, shared objects for the Streamlit pages (config, database, detector)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import Config, load_config
from src.database.repository import InspectionRepository
from src.detection.inference import ModelNotAvailableError, YoloDetector
from src.inspection.limitations import DISCLAIMER
from src.ui.helpers import weights_imgsz


@st.cache_resource
def get_config() -> Config:
    return load_config()


@st.cache_resource
def get_repo() -> InspectionRepository:
    return InspectionRepository(get_config().path("database"))


def class_names() -> dict[str, str]:
    return {c.code: c.name for c in get_config().classes}


def class_codes() -> list[str]:
    return [c.code for c in get_config().classes]


def inspections_dir() -> Path:
    cfg = get_config()
    return (cfg.root / cfg.section("detection")["inspections_dir"]).resolve()


@st.cache_resource(show_spinner="Loading and warming up the detector (first time only)…")
def _load_detector(path: str, mtime: float) -> YoloDetector:
    cfg = get_config()
    det = YoloDetector(Path(path), class_names(), imgsz=weights_imgsz(Path(path), cfg.section("detection")["imgsz"]),
                       device_preference=cfg.section("device")["preference"])
    det.warmup()
    return det


def get_detector(path: Path) -> YoloDetector:
    """Load (and cache) a detector; a changed weights file is reloaded because mtime is part of the key."""
    if not path.is_file():
        raise ModelNotAvailableError(f"Detector weights not found at {path}")
    return _load_detector(str(path), path.stat().st_mtime)


def disclaimer() -> None:
    st.warning(DISCLAIMER, icon="⚠️")
