"""Safe image loading and validation.

Images are decoded from bytes with OpenCV. The decoded content — not the file
extension — decides whether an upload is a valid image.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULT_ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


class ImageValidationError(ValueError):
    """Raised when an image is missing, corrupt, unsupported or too large."""


def decode_image(
    data: bytes,
    *,
    max_bytes: int = 20 * 1024 * 1024,
    max_side_px: int = 8000,
) -> np.ndarray:
    """Decode raw bytes into a BGR ``uint8`` image, validating size and content."""
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"The file is too large ({len(data) / 1e6:.1f} MB; limit {max_bytes / 1e6:.0f} MB)."
        )
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageValidationError("The file is not a readable image or is corrupt.")
    h, w = image.shape[:2]
    if h < 16 or w < 16:
        raise ImageValidationError(f"The image is too small ({w}x{h} px).")
    if max(h, w) > max_side_px:
        raise ImageValidationError(
            f"The image is too large ({w}x{h} px; longest side limit {max_side_px} px)."
        )
    return image


def load_image(
    path: str | Path,
    *,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
    max_bytes: int = 20 * 1024 * 1024,
    max_side_px: int = 8000,
) -> np.ndarray:
    """Load an image file from disk (works with non-ASCII Windows paths)."""
    p = Path(path)
    if not p.is_file():
        raise ImageValidationError(f"File not found: {p}")
    if p.suffix.lower() not in allowed_extensions:
        raise ImageValidationError(
            f"Unsupported file type {p.suffix!r}; allowed: {', '.join(allowed_extensions)}"
        )
    return decode_image(p.read_bytes(), max_bytes=max_bytes, max_side_px=max_side_px)
