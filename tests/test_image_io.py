import cv2
import numpy as np
import pytest

from src.processing.image_io import ImageValidationError, decode_image, load_image


def _png_bytes(w=64, h=48) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = (0, 0, 255)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_decode_valid_png():
    img = decode_image(_png_bytes())
    assert img.shape == (48, 64, 3)
    assert img.dtype == np.uint8


def test_empty_bytes_rejected():
    with pytest.raises(ImageValidationError, match="empty"):
        decode_image(b"")


def test_corrupt_bytes_rejected():
    with pytest.raises(ImageValidationError, match="corrupt"):
        decode_image(b"this is not an image" * 10)


def test_truncated_png_rejected():
    data = _png_bytes()
    with pytest.raises(ImageValidationError):
        decode_image(data[:40])


def test_file_size_limit():
    with pytest.raises(ImageValidationError, match="too large"):
        decode_image(_png_bytes(), max_bytes=10)


def test_pixel_limit():
    with pytest.raises(ImageValidationError, match="longest side"):
        decode_image(_png_bytes(w=200, h=50), max_side_px=100)


def test_tiny_image_rejected():
    with pytest.raises(ImageValidationError, match="too small"):
        decode_image(_png_bytes(w=8, h=8))


def test_load_from_disk_non_ascii_path(tmp_path):
    folder = tmp_path / "سڑک images"
    folder.mkdir()
    p = folder / "road.png"
    p.write_bytes(_png_bytes())
    assert load_image(p).shape == (48, 64, 3)


def test_wrong_extension_rejected(tmp_path):
    p = tmp_path / "road.gif"
    p.write_bytes(_png_bytes())
    with pytest.raises(ImageValidationError, match="Unsupported"):
        load_image(p)


def test_disguised_text_file_rejected(tmp_path):
    p = tmp_path / "fake.jpg"
    p.write_text("not really a jpeg", encoding="utf-8")
    with pytest.raises(ImageValidationError):
        load_image(p)


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ImageValidationError, match="not found"):
        load_image(tmp_path / "missing.jpg")
