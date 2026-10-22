"""Compute-device selection with a guaranteed CPU fallback.

``torch.cuda.is_available()`` can return True even when the installed PyTorch
build has no kernels for the GPU's architecture (e.g. an older Pascal GPU such
as the MX230). We therefore run a tiny real operation on the GPU before
trusting it, and fall back to the CPU on any failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    device: str          # "cpu" or "cuda:N"
    name: str            # human-readable device name
    reason: str          # why this device was chosen


def cuda_works(index: int = 0, torch_module=None) -> tuple[bool, str]:
    """Return (ok, message) after attempting a real computation on ``cuda:index``."""
    try:
        torch = torch_module
        if torch is None:
            import torch  # noqa: PLC0415 — imported lazily so CPU-only use stays fast
        if not torch.cuda.is_available():
            return False, "CUDA not available in this PyTorch build or driver"
        if index >= torch.cuda.device_count():
            return False, f"No CUDA device with index {index}"
        x = torch.ones((8, 8), device=f"cuda:{index}")
        y = (x @ x).sum().item()
        if y != 512.0:
            return False, f"CUDA test computation returned {y}, expected 512"
        return True, torch.cuda.get_device_name(index)
    except Exception as exc:  # any failure means "do not use the GPU"
        return False, f"CUDA test failed: {exc}"


def select_device(preference: str = "auto", torch_module=None) -> DeviceInfo:
    """Choose a compute device.

    ``preference`` is ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"cuda:N"``. A GPU
    request that fails the self-test falls back to the CPU instead of crashing.
    """
    pref = (preference or "auto").strip().lower()
    if pref == "cpu":
        return DeviceInfo("cpu", "CPU", "CPU requested in configuration")

    if pref == "auto":
        index = 0
    elif pref == "cuda":
        index = 0
    elif pref.startswith("cuda:") and pref[5:].isdigit():
        index = int(pref[5:])
    else:
        raise ValueError(f"Unsupported device preference: {preference!r}")

    ok, message = cuda_works(index, torch_module=torch_module)
    if ok:
        return DeviceInfo(f"cuda:{index}", message, "CUDA self-test passed")

    logger.warning("Falling back to CPU: %s", message)
    return DeviceInfo("cpu", "CPU", f"Fell back to CPU — {message}")
