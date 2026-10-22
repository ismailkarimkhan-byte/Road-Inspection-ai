"""Report the installed stack and verify the compute device with a real workload.

Usage:  .venv\\Scripts\\python.exe scripts\\check_environment.py
"""

from __future__ import annotations

import importlib
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detection.device import select_device  # noqa: E402

PACKAGES = ["numpy", "cv2", "pandas", "sklearn", "skimage", "matplotlib",
            "torch", "torchvision", "ultralytics", "streamlit"]


def main() -> int:
    print(f"Python   {sys.version.split()[0]} ({platform.platform()})")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  {name:12s} {getattr(mod, '__version__', '?')}")
        except Exception as exc:
            print(f"  {name:12s} not installed ({type(exc).__name__})")

    try:
        import torch
    except ImportError:
        print("PyTorch not installed — skipping device checks.")
        return 0

    print(f"\nPyTorch CUDA build : {torch.version.cuda}")
    print(f"cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        arch_list = torch.cuda.get_arch_list()
        print(f"GPU                : {torch.cuda.get_device_name(0)} (capability {major}.{minor})")
        print(f"Compiled archs     : {' '.join(arch_list)}")
        print(f"GPU arch in build  : {arch in arch_list}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM               : {props.total_memory / 1024**3:.2f} GB")

    cfg = load_config()
    info = select_device(cfg.section("device")["preference"])
    print(f"\nSelected device    : {info.device} — {info.name} ({info.reason})")

    # Small timed benchmark: 2048x2048 matmul on CPU and (if selected) GPU.
    for dev in ["cpu"] + ([info.device] if info.device != "cpu" else []):
        a = torch.randn(2048, 2048, device=dev)
        _ = a @ a  # warm-up
        if dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = a @ a
        if dev != "cpu":
            torch.cuda.synchronize()
        print(f"matmul 2048² x5 on {dev:7s}: {time.perf_counter() - t0:.3f} s")

    # Convolution test exercises cuDNN, which detection models depend on.
    if info.device != "cpu":
        conv = torch.nn.Conv2d(3, 16, 3).to(info.device)
        with torch.no_grad():
            out = conv(torch.randn(1, 3, 640, 640, device=info.device))
        torch.cuda.synchronize()
        print(f"cuDNN conv2d test  : OK, output {tuple(out.shape)}")
        if hasattr(torch.amp, "autocast"):
            with torch.no_grad(), torch.amp.autocast("cuda"):
                out = conv(torch.randn(1, 3, 640, 640, device=info.device))
            print(f"AMP fp16 conv test : OK, dtype {out.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
