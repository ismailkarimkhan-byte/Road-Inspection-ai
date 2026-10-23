import numpy as np
import pytest

from src.data.splits import assign_splits, dhash, group_near_duplicates


def _img(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((64, 64)) * 255).astype(np.uint8)


def test_dhash_identical_and_brightness_shift():
    a = _img(1)
    brighter = np.clip(a.astype(int) + 20, 0, 255).astype(np.uint8)
    assert dhash(a) == dhash(a.copy())
    assert bin(dhash(a) ^ dhash(brighter)).count("1") <= 6


def test_dhash_different_images_differ():
    assert bin(dhash(_img(1)) ^ dhash(_img(2))).count("1") > 10


def test_grouping_is_transitive():
    # 0 and 1 differ by 1 bit, 1 and 2 by 1 bit, 3 is far away.
    groups = group_near_duplicates([0b000, 0b001, 0b011, (1 << 63) - 1], max_distance=1)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_splits_are_deterministic_and_proportional():
    keys = [f"img_{i:04d}" for i in range(1000)]
    groups = list(range(1000))
    a = assign_splits(keys, groups, seed=7)
    assert a == assign_splits(keys, groups, seed=7)
    assert a != assign_splits(keys, groups, seed=8)
    counts = {s: a.count(s) for s in ("train", "val", "test")}
    assert counts == pytest.approx({"train": 700, "val": 150, "test": 150}, abs=2)


def test_groups_never_cross_splits():
    keys = [f"k{i}" for i in range(300)]
    groups = [i // 5 for i in range(300)]
    splits = assign_splits(keys, groups)
    for g in set(groups):
        assert len({splits[i] for i in range(300) if groups[i] == g}) == 1


def test_bad_ratios():
    with pytest.raises(ValueError):
        assign_splits(["a"], [0], ratios=(0.5, 0.5, 0.5))
