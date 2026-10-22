"""Time YOLO forward+backward passes on CPU and GPU with random input.

Only measures raw compute speed (no data loading, no real labels), to decide
which device to train on. Usage:
    .venv\\Scripts\\python.exe scripts\\benchmark_training_step.py --imgsz 640 --batch 4
"""

from __future__ import annotations

import argparse
import time

import torch
from ultralytics.nn.tasks import DetectionModel


def _tensors(obj):
    """Yield every tensor in a nested list/tuple/dict model output."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def bench(device: str, imgsz: int, batch: int, steps: int, amp: bool) -> float:
    model = DetectionModel("yolo11n.yaml", nc=4, verbose=False).to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(batch, 3, imgsz, imgsz, device=device)
    use_amp = amp and device.startswith("cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x)
            loss = sum(t.float().mean() for t in _tensors(out))
        loss.backward()
        opt.step()

    step()  # warm-up
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    per_step = (time.perf_counter() - t0) / steps
    mem = f", peak VRAM {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB" if device.startswith("cuda") else ""
    print(f"{device:7s} amp={use_amp!s:5s} imgsz={imgsz} batch={batch}: {per_step:.2f} s/step{mem}")
    return per_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    bench("cpu", args.imgsz, args.batch, args.steps, amp=False)
    if torch.cuda.is_available():
        bench("cuda:0", args.imgsz, args.batch, args.steps, amp=False)
        bench("cuda:0", args.imgsz, args.batch, args.steps, amp=True)


if __name__ == "__main__":
    main()
