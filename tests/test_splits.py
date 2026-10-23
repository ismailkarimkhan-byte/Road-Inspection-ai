import numpy as np
import pytest

from src.data.splits import (
    assign_splits,
    dhash,
    group_near_duplicates,
    hamming_to_all,
    hash_to_hex,
    leakage_report,
)


def _img(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((64, 64)) * 255).astype(np.uint8)


def _dist(a, b):
    return int(hamming_to_all(a[None, :], b)[0])


def test_dhash_shape_and_hex():
    h = dhash(_img(1))
    assert h.dtype == np.uint64 and h.shape == (4,)  # 256 bits
    assert len(hash_to_hex(h)) == 64
    assert dhash(_img(1), hash_size=8).shape == (1,)


def test_dhash_invalid_size():
    with pytest.raises(ValueError):
        dhash(_img(1), hash_size=10)


def test_dhash_identical_and_brightness_shift():
    a = _img(1)
    brighter = np.clip(a.astype(int) + 20, 0, 255).astype(np.uint8)
    assert _dist(dhash(a), dhash(a.copy())) == 0
    assert _dist(dhash(a), dhash(brighter)) <= 25


def test_dhash_different_images_differ():
    assert _dist(dhash(_img(1)), dhash(_img(2))) > 80


def test_grouping_is_transitive():
    # Single-word hashes: 0 and 1 differ by 1 bit, 1 and 3 by 1 bit, last one is far away.
    groups = group_near_duplicates([0b000, 0b001, 0b011, (1 << 63) - 1], max_distance=1)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_grouping_multiword():
    a = dhash(_img(1))
    near = a.copy()
    near[0] ^= np.uint64(0b111)  # 3 bits different
    far = dhash(_img(2))
    groups = group_near_duplicates(np.stack([a, near, far]), max_distance=5)
    assert groups[0] == groups[1] != groups[2]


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


def test_large_group_goes_to_train_and_splits_stay_balanced():
    n = 1000
    keys = [f"k{i:04d}" for i in range(n)]
    groups = [0] * 150 + list(range(1, n - 150 + 1))  # one group of 15 %
    splits = assign_splits(keys, groups, seed=3)
    assert {splits[i] for i in range(150)} == {"train"}
    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    assert counts == pytest.approx({"train": 700, "val": 150, "test": 150}, abs=2)


def test_small_dataset_singletons_are_not_forced_to_train():
    keys = [f"k{i}" for i in range(30)]
    splits = assign_splits(keys, list(range(30)))
    assert splits.count("val") > 0 and splits.count("test") > 0


def test_bad_ratios():
    with pytest.raises(ValueError):
        assign_splits(["a"], [0], ratios=(0.5, 0.5, 0.5))


def test_leakage_report():
    base = [dhash(_img(i)) for i in range(4)]
    copy_of_0 = base[0].copy()
    hashes = np.stack(base + [copy_of_0])
    report = leakage_report(hashes, ["train", "train", "val", "test", "test"], thresholds=(0, 50))
    assert report["test"]["images"] == 2
    assert report["test"]["share_within"][0] == 0.5   # the copy matches a train image exactly
    assert report["val"]["share_within"][0] == 0.0
