import cv2
import numpy as np
import pytest

from src.processing.operations import OPERATIONS, clahe, crop_roi, threshold
from src.processing.pipeline import Step, edge_density, run_pipeline, side_by_side


@pytest.fixture
def road():
    """Synthetic 'road': grey asphalt with mild noise, a dark crack line and a dark pothole."""
    rng = np.random.default_rng(0)
    img = np.full((120, 160, 3), 140, np.uint8)
    img = cv2.add(img, rng.integers(0, 20, img.shape, dtype=np.uint8))
    cv2.line(img, (10, 60), (150, 70), (40, 40, 40), 2)
    cv2.circle(img, (120, 30), 12, (30, 30, 30), -1)
    return img


@pytest.mark.parametrize("key", list(OPERATIONS))
def test_every_operation_runs_with_defaults(road, key):
    before = road.copy()
    out = OPERATIONS[key].apply(road)
    assert out.dtype == np.uint8
    assert out.ndim in (2, 3)
    assert np.array_equal(road, before), "input must not be modified"


@pytest.mark.parametrize("key", list(OPERATIONS))
def test_every_operation_accepts_grayscale(road, key):
    gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
    assert OPERATIONS[key].apply(gray).dtype == np.uint8


@pytest.mark.parametrize("key", list(OPERATIONS))
def test_every_operation_has_explanation(key):
    op = OPERATIONS[key]
    assert len(op.explanation) > 40 and op.title


def test_grayscale_shape(road):
    assert OPERATIONS["grayscale"].apply(road).shape == road.shape[:2]


def test_clahe_increases_contrast_of_flat_image():
    rng = np.random.default_rng(1)
    low_contrast = (100 + rng.integers(0, 10, (64, 64))).astype(np.uint8)
    assert clahe(low_contrast).std() > low_contrast.std()


def test_clahe_keeps_colour_shape(road):
    assert clahe(road).shape == road.shape


def test_blur_reduces_noise(road):
    gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
    patch = (slice(85, 115), slice(10, 60))  # plain asphalt area
    assert OPERATIONS["gaussian_blur"].apply(gray)[patch].std() < gray[patch].std()
    assert OPERATIONS["median_blur"].apply(gray)[patch].std() < gray[patch].std()


def test_even_kernel_is_made_odd(road):
    OPERATIONS["gaussian_blur"].apply(road, kernel_size=4)  # would raise in OpenCV if even


def test_canny_finds_crack_edges(road):
    edges = OPERATIONS["canny"].apply(road)
    assert set(np.unique(edges)) <= {0, 255}
    assert edges[55:75, 20:140].any()          # edges along the crack
    assert not edges[90:115, 20:60].any()      # nothing on plain asphalt


def test_threshold_marks_dark_damage_white(road):
    for method in ("fixed", "otsu", "adaptive"):
        binary = threshold(road, method=method, value=90)
        assert binary[30, 120] == 255, method   # pothole centre
    assert threshold(road, method="otsu")[100, 30] == 0  # asphalt


def test_threshold_unknown_method(road):
    with pytest.raises(ValueError):
        threshold(road, method="magic")


def test_morphology_behaviour():
    img = np.zeros((50, 50), np.uint8)
    img[20:30, 20:30] = 255
    img[5, 5] = 255  # isolated speck
    area = lambda a: int(np.count_nonzero(a))
    assert area(OPERATIONS["erode"].apply(img)) < area(img)
    assert area(OPERATIONS["dilate"].apply(img)) > area(img)
    opened = OPERATIONS["opening"].apply(img)
    assert opened[5, 5] == 0 and opened[25, 25] == 255
    holed = img.copy()
    holed[25, 25] = 0
    assert OPERATIONS["closing"].apply(holed)[25, 25] == 255


def test_roi_crop(road):
    out = crop_roi(road, x=0.5, y=0.5, width=0.5, height=0.5)
    assert out.shape == (60, 80, 3)
    with pytest.raises(ValueError):
        crop_roi(road, x=1.2)


def test_parameter_validation(road):
    with pytest.raises(ValueError, match="unknown"):
        OPERATIONS["canny"].apply(road, threshold=3)
    with pytest.raises(ValueError, match="outside"):
        OPERATIONS["clahe"].apply(road, clip_limit=100)
    with pytest.raises(ValueError, match="one of"):
        OPERATIONS["erode"].apply(road, shape="hexagon")


def test_rejects_bad_images():
    with pytest.raises(TypeError):
        OPERATIONS["grayscale"].apply(np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError):
        OPERATIONS["grayscale"].apply(np.zeros((10, 10, 4), np.uint8))


def test_pipeline_returns_each_step(road):
    steps = [Step("grayscale", {}), Step("clahe", {"clip_limit": 3.0}),
             Step("gaussian_blur", {"kernel_size": 5}), Step("canny", {"low": 40, "high": 120}),
             Step("closing", {"kernel_size": 5})]
    results = run_pipeline(road, steps)
    assert [r.step.op for r in results] == [s.op for s in steps]
    assert results[-1].image.shape == road.shape[:2]
    assert 0 < edge_density(results[-1].image) < 0.5


def test_pipeline_validates_before_running(road):
    with pytest.raises(ValueError):
        run_pipeline(road, [Step("grayscale", {}), Step("nope", {})])
    with pytest.raises(ValueError):
        run_pipeline(road, [Step("grayscale", {}), Step("canny", {"low": -5})])


def test_side_by_side(road):
    gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
    sheet = side_by_side([road, gray], ["Original", "Gray"], height=100)
    assert sheet.shape[0] == 132 and sheet.ndim == 3
    with pytest.raises(ValueError):
        side_by_side([road], ["a", "b"])
