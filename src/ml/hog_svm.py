"""HOG feature extraction and SVM patch classifier (classical ML baseline).

This is a **patch classifier**: given a square image region, it predicts one of
background / D00 / D10 / D20 / D40. It does not locate damage, so its metrics
are classification metrics and must not be compared directly with the
detector's mAP.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class HogParams:
    size: int = 64
    orientations: int = 9
    pixels_per_cell: int = 8
    cells_per_block: int = 2

    @property
    def n_features(self) -> int:
        blocks = self.size // self.pixels_per_cell - self.cells_per_block + 1
        return blocks * blocks * self.cells_per_block ** 2 * self.orientations


def hog_features(patches: np.ndarray | list[np.ndarray], params: HogParams = HogParams()) -> np.ndarray:
    """HOG vectors (n × n_features, float32) for size×size BGR or grayscale patches.

    Uses scikit-image's reference HOG (Dalal & Triggs, 2005) with L2-Hys block
    normalisation. (OpenCV 5 moved its HOGDescriptor out of the main package.)
    """
    feats = np.empty((len(patches), params.n_features), dtype=np.float32)
    for i, p in enumerate(patches):
        if p.shape[:2] != (params.size, params.size):
            raise ValueError(f"Patch {i} has shape {p.shape[:2]}, expected {params.size}x{params.size}")
        gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) if p.ndim == 3 else p
        feats[i] = hog(
            gray,
            orientations=params.orientations,
            pixels_per_cell=(params.pixels_per_cell, params.pixels_per_cell),
            cells_per_block=(params.cells_per_block, params.cells_per_block),
            block_norm="L2-Hys",
            feature_vector=True,
        )
    return feats


def build_model(C: float = 0.1, seed: int = 42) -> Pipeline:
    """Standardise features, then a linear SVM with class weights balanced by frequency."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("svm", LinearSVC(C=C, class_weight="balanced", max_iter=20000, random_state=seed)),
    ])


@dataclass
class SavedClassifier:
    model: Pipeline
    classes: list[str]
    hog: HogParams
    meta: dict = field(default_factory=dict)

    def predict(self, patches) -> list[str]:
        return list(self.model.predict(hog_features(patches, self.hog)))

    def decision_scores(self, patches) -> np.ndarray:
        """Raw SVM margins per class — **not** probabilities."""
        return self.model.decision_function(hog_features(patches, self.hog))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, folder / "model.joblib")
        (folder / "config.json").write_text(json.dumps(
            {"classes": self.classes, "hog": asdict(self.hog), "meta": self.meta}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "SavedClassifier":
        folder = Path(folder)
        if not (folder / "model.joblib").is_file():
            raise FileNotFoundError(f"No trained HOG+SVM model in {folder}")
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        return cls(joblib.load(folder / "model.joblib"), cfg["classes"], HogParams(**cfg["hog"]), cfg["meta"])
