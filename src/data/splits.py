"""Leakage-aware, deterministic train/val/test splitting.

Road-damage datasets are captured while driving, so the same location is often
photographed several times. Such images must not be split between training and
test data. We group near-duplicates with a perceptual difference hash (dHash)
and assign whole groups to one split.

Why 256-bit hashes (hash_size=16): on RDD2022 India, 64-bit hashes could not
separate "same place" from "similar-looking road", and transitive grouping
merged 1,495 unrelated images into one group. See docs/dataset.md.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

DEFAULT_HASH_SIZE = 16


def dhash(image: np.ndarray, hash_size: int = DEFAULT_HASH_SIZE) -> np.ndarray:
    """Difference hash as an array of uint64 words (hash_size² bits; hash_size² must be a multiple of 64)."""
    if (hash_size * hash_size) % 64:
        raise ValueError("hash_size² must be a multiple of 64 (use 8, 16, 24, ...)")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64)


def dhash_file(path: str | Path, hash_size: int = DEFAULT_HASH_SIZE) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot decode image {path}")
    return dhash(img, hash_size)


def hash_to_hex(words: np.ndarray) -> str:
    return "".join(f"{int(w):016x}" for w in words)


def _popcount64(x: np.ndarray) -> np.ndarray:
    """Number of set bits for each element of a uint64 array."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def hamming_to_all(hashes: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Hamming distance from hash ``h`` (w words) to every row of ``hashes`` (n×w)."""
    return _popcount64(hashes ^ h).sum(axis=1).astype(int)


def _as_matrix(hashes) -> np.ndarray:
    arr = np.asarray(hashes, dtype=np.uint64)
    return arr.reshape(len(arr), -1)


def group_near_duplicates(hashes, max_distance: int) -> list[int]:
    """Return a group id per hash; hashes within ``max_distance`` bits share a group.

    Grouping is transitive (union-find), so chains of similar images end up together.
    ``hashes`` is an n×w uint64 array (or a list of ints for single-word hashes).
    """
    arr = _as_matrix(hashes)
    n = len(arr)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        dist = hamming_to_all(arr[i + 1:], arr[i])
        for j in np.nonzero(dist <= max_distance)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    roots = [find(i) for i in range(n)]
    remap: dict[int, int] = {}
    return [remap.setdefault(r, len(remap)) for r in roots]


def assign_splits(
    keys: Sequence[str],
    groups: Sequence[int],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    large_group_frac: float = 0.02,
) -> list[str]:
    """Assign each item to 'train', 'val' or 'test', keeping groups together.

    Groups larger than ``large_group_frac`` of the data are always placed in
    train, so one big group cannot swamp the smaller val/test splits. The other
    groups are ordered by a seeded hash of their members' keys (stable across
    runs and machines) and fill the splits up to their target shares.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    members: dict[int, list[int]] = {}
    for idx, g in enumerate(groups):
        members.setdefault(g, []).append(idx)

    n = len(keys)
    result = [""] * n
    filled = 0
    big = [g for g, m in members.items() if len(m) > 1 and len(m) > large_group_frac * n]
    for g in big:
        for i in members[g]:
            result[i] = "train"
        filled += len(members[g])

    def order(g: int) -> str:
        first = min(keys[i] for i in members[g])
        return hashlib.sha256(f"{seed}:{first}".encode()).hexdigest()

    targets = [ratios[0] * n, (ratios[0] + ratios[1]) * n]
    for g in sorted((g for g in members if g not in big), key=order):
        split = "train" if filled < targets[0] else ("val" if filled < targets[1] else "test")
        for i in members[g]:
            result[i] = split
        filled += len(members[g])
    return result


def leakage_report(hashes, splits: Sequence[str], thresholds: Sequence[int] = (30, 50, 60, 70)) -> dict:
    """For val/test images, how close is the most similar *training* image?

    Grouping removes the closest pairs, but cannot prove two images show
    different places. This reports the residual similarity so test metrics can
    be interpreted honestly.
    """
    arr = _as_matrix(hashes)
    split_arr = np.asarray(splits)
    train = arr[split_arr == "train"]
    out = {}
    for s in ("val", "test"):
        rows = arr[split_arr == s]
        if not len(rows) or not len(train):
            continue
        nearest = np.array([hamming_to_all(train, h).min() for h in rows])
        out[s] = {
            "images": int(len(rows)),
            "nearest_train_distance_percentiles": {p: int(np.percentile(nearest, p)) for p in (1, 5, 25, 50)},
            "share_within": {t: round(float((nearest <= t).mean()), 4) for t in thresholds},
        }
    return out
