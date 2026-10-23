"""OpenCV image-processing operations for the Digital Image Processing laboratory.

Each operation is registered with its adjustable parameters and a plain-language
explanation, so the user interface can build its controls and help text from
this single source.

These operations are for demonstration and analysis. They are **not** part of
the detector's input pipeline: the detector receives the original image unless
a controlled experiment shows a measured benefit (see docs).

All functions take a ``uint8`` image (BGR colour or single-channel grayscale),
never modify their input, and return a new ``uint8`` image.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


# --------------------------------------------------------------------------- helpers

def _check(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Expected a uint8 NumPy image")
    if image.ndim == 3 and image.shape[2] == 3:
        return
    if image.ndim == 2:
        return
    raise ValueError(f"Expected HxW or HxWx3 image, got shape {image.shape}")


def to_gray(image: np.ndarray) -> np.ndarray:
    _check(image)
    return image.copy() if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _odd(k: int) -> int:
    k = int(k)
    if k < 1:
        raise ValueError("Kernel size must be at least 1")
    return k if k % 2 == 1 else k + 1


def _kernel(size: int, shape: str) -> np.ndarray:
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    if shape not in shapes:
        raise ValueError(f"Unknown kernel shape {shape!r}")
    k = _odd(size)
    return cv2.getStructuringElement(shapes[shape], (k, k))


def _binary_input(image: np.ndarray) -> np.ndarray:
    """Morphology works best on binary/grayscale data; colour input is converted."""
    return to_gray(image)


# --------------------------------------------------------------------------- operations

def grayscale(image: np.ndarray) -> np.ndarray:
    return to_gray(image)


def clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    Colour images are equalised on the lightness channel (LAB colour space) so
    colours are not distorted.
    """
    _check(image)
    if clip_limit <= 0 or tile_grid < 1:
        raise ValueError("clip_limit must be > 0 and tile_grid >= 1")
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    if image.ndim == 2:
        return op.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gaussian_blur(image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0) -> np.ndarray:
    _check(image)
    k = _odd(kernel_size)
    return cv2.GaussianBlur(image, (k, k), float(sigma))


def median_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    _check(image)
    k = max(3, _odd(kernel_size))
    return cv2.medianBlur(image, k)


def bilateral_filter(image: np.ndarray, diameter: int = 9, sigma_color: float = 75,
                     sigma_space: float = 75) -> np.ndarray:
    _check(image)
    return cv2.bilateralFilter(image, int(diameter), float(sigma_color), float(sigma_space))


def canny(image: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    gray = to_gray(image)
    if not 0 <= low < high <= 255 * 4:
        raise ValueError("Require 0 <= low < high")
    return cv2.Canny(gray, int(low), int(high))


def threshold(image: np.ndarray, method: str = "otsu", value: int = 127,
              block_size: int = 31, c: int = 5, invert: bool = True) -> np.ndarray:
    """Turn a grayscale image into black and white.

    ``invert=True`` makes dark regions (cracks, potholes) white in the output,
    which is the convention morphology operations expect for "objects".
    """
    gray = to_gray(image)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "fixed":
        return cv2.threshold(gray, int(value), 255, mode)[1]
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        b = max(3, _odd(block_size))
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, b, int(c))
    raise ValueError(f"Unknown threshold method {method!r}")


def erode(image: np.ndarray, kernel_size: int = 3, iterations: int = 1, shape: str = "rect") -> np.ndarray:
    return cv2.erode(_binary_input(image), _kernel(kernel_size, shape), iterations=int(iterations))


def dilate(image: np.ndarray, kernel_size: int = 3, iterations: int = 1, shape: str = "rect") -> np.ndarray:
    return cv2.dilate(_binary_input(image), _kernel(kernel_size, shape), iterations=int(iterations))


def opening(image: np.ndarray, kernel_size: int = 3, iterations: int = 1, shape: str = "rect") -> np.ndarray:
    return cv2.morphologyEx(_binary_input(image), cv2.MORPH_OPEN, _kernel(kernel_size, shape),
                            iterations=int(iterations))


def closing(image: np.ndarray, kernel_size: int = 3, iterations: int = 1, shape: str = "rect") -> np.ndarray:
    return cv2.morphologyEx(_binary_input(image), cv2.MORPH_CLOSE, _kernel(kernel_size, shape),
                            iterations=int(iterations))


def crop_roi(image: np.ndarray, x: float = 0.0, y: float = 0.4, width: float = 1.0,
             height: float = 0.6) -> np.ndarray:
    """Crop a region of interest given as fractions (0–1) of the image size.

    The default keeps the lower 60 % of the frame, where the road surface
    usually is in vehicle-mounted photos.
    """
    _check(image)
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError("ROI fractions must lie in [0, 1]")
    h, w = image.shape[:2]
    x1, y1 = int(round(x * w)), int(round(y * h))
    x2, y2 = min(w, int(round((x + width) * w))), min(h, int(round((y + height) * h)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError("ROI is empty")
    return image[y1:y2, x1:x2].copy()


# --------------------------------------------------------------------------- registry

@dataclass(frozen=True)
class Param:
    name: str
    kind: str                     # "int" | "float" | "choice" | "bool"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""


@dataclass(frozen=True)
class Operation:
    key: str
    title: str
    func: Callable[..., np.ndarray]
    explanation: str
    params: tuple[Param, ...] = field(default_factory=tuple)

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fill defaults, reject unknown names and out-of-range values."""
        known = {p.name: p for p in self.params}
        unknown = set(params) - set(known)
        if unknown:
            raise ValueError(f"{self.key}: unknown parameter(s) {sorted(unknown)}")
        out = self.defaults() | params
        for name, value in out.items():
            p = known[name]
            if p.kind == "choice" and value not in p.choices:
                raise ValueError(f"{self.key}.{name} must be one of {p.choices}")
            if p.kind in ("int", "float"):
                if p.min is not None and value < p.min or p.max is not None and value > p.max:
                    raise ValueError(f"{self.key}.{name}={value} outside [{p.min}, {p.max}]")
        return out

    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        return self.func(image, **self.validate(params))


_K = Param("kernel_size", "int", 3, 1, 31, 2, help="Size of the neighbourhood (odd number of pixels).")
_IT = Param("iterations", "int", 1, 1, 10, 1, help="How many times to repeat the operation.")
_SH = Param("shape", "choice", "rect", choices=("rect", "ellipse", "cross"), help="Shape of the structuring element.")

OPERATIONS: dict[str, Operation] = {op.key: op for op in [
    Operation("grayscale", "Grayscale conversion", grayscale,
              "Removes colour and keeps only brightness. Cracks and potholes are mainly "
              "differences in brightness, so most later steps work on a grayscale image."),
    Operation("clahe", "Contrast enhancement (CLAHE)", clahe,
              "Boosts local contrast tile by tile, with a limit so noise is not over-amplified. "
              "Helps reveal faint cracks in shadows or on washed-out asphalt.",
              (Param("clip_limit", "float", 2.0, 0.5, 10.0, 0.5, help="Higher = stronger contrast."),
               Param("tile_grid", "int", 8, 2, 32, 1, help="Number of tiles per side."))),
    Operation("gaussian_blur", "Gaussian blur", gaussian_blur,
              "Smooths the image by averaging each pixel with its neighbours (weighted by a bell "
              "curve). Reduces grain and texture noise before edge detection, but also softens "
              "thin cracks if the kernel is too large.",
              (Param("kernel_size", "int", 5, 1, 31, 2, help="Odd blur size in pixels."),
               Param("sigma", "float", 0.0, 0.0, 10.0, 0.5, help="Spread; 0 = derived from kernel size."))),
    Operation("median_blur", "Median blur", median_blur,
              "Replaces each pixel with the median of its neighbours. Removes salt-and-pepper "
              "noise and small gravel texture while keeping edges sharper than a Gaussian blur.",
              (Param("kernel_size", "int", 5, 3, 31, 2, help="Odd window size in pixels."),)),
    Operation("bilateral", "Bilateral filter", bilateral_filter,
              "Edge-preserving smoothing: averages only neighbours that are close in both "
              "position and brightness, so surface texture is smoothed but crack edges remain.",
              (Param("diameter", "int", 9, 3, 25, 2), Param("sigma_color", "float", 75, 10, 200, 5),
               Param("sigma_space", "float", 75, 10, 200, 5))),
    Operation("canny", "Canny edge detection", canny,
              "Finds places where brightness changes sharply (edges). Crack borders show up as "
              "thin white lines. Pixels above the high threshold are strong edges; pixels between "
              "the thresholds are kept only if connected to strong edges.",
              (Param("low", "int", 50, 0, 500, 5, help="Lower hysteresis threshold."),
               Param("high", "int", 150, 1, 1000, 5, help="Upper hysteresis threshold."))),
    Operation("threshold", "Thresholding", threshold,
              "Converts the image to pure black and white. 'fixed' uses one cut-off, 'otsu' picks "
              "the cut-off automatically from the histogram, 'adaptive' computes a local cut-off "
              "for each area, which copes better with shadows. Inverted so dark damage becomes white.",
              (Param("method", "choice", "otsu", choices=("fixed", "otsu", "adaptive")),
               Param("value", "int", 127, 0, 255, 1, help="Cut-off for 'fixed'."),
               Param("block_size", "int", 31, 3, 151, 2, help="Neighbourhood size for 'adaptive'."),
               Param("c", "int", 5, -20, 20, 1, help="Constant subtracted for 'adaptive'."),
               Param("invert", "bool", True))),
    Operation("erode", "Erosion", erode,
              "Shrinks white regions: a pixel stays white only if its whole neighbourhood is white. "
              "Removes small white specks but also thins cracks.", (_K, _IT, _SH)),
    Operation("dilate", "Dilation", dilate,
              "Grows white regions: a pixel becomes white if any neighbour is white. Joins broken "
              "crack fragments and fills small gaps, but also enlarges noise.", (_K, _IT, _SH)),
    Operation("opening", "Morphological opening", opening,
              "Erosion followed by dilation. Removes small isolated specks while roughly keeping "
              "the size of larger shapes.", (_K, _IT, _SH)),
    Operation("closing", "Morphological closing", closing,
              "Dilation followed by erosion. Fills small holes and bridges narrow gaps along a "
              "crack while roughly keeping its size.", (_K, _IT, _SH)),
    Operation("roi", "Region of interest", crop_roi,
              "Keeps only part of the image (given as fractions of width and height), for example "
              "the road surface, discarding sky, vehicles and roadside.",
              (Param("x", "float", 0.0, 0.0, 0.99, 0.05), Param("y", "float", 0.4, 0.0, 0.99, 0.05),
               Param("width", "float", 1.0, 0.01, 1.0, 0.05), Param("height", "float", 0.6, 0.01, 1.0, 0.05))),
]}
