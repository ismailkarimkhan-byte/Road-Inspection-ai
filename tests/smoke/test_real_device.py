"""Smoke tests against the real PyTorch install. Run with: pytest -m smoke"""

import pytest

torch = pytest.importorskip("torch")

from src.detection.device import select_device  # noqa: E402

pytestmark = pytest.mark.smoke


def test_cpu_always_works():
    info = select_device("cpu")
    x = torch.ones(4, 4, device=info.device)
    assert (x @ x).sum().item() == 64.0


def test_auto_selection_returns_usable_device():
    info = select_device("auto")
    x = torch.ones(4, 4, device=info.device)
    assert (x @ x).sum().item() == 64.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA GPU")
def test_gpu_architecture_is_compiled_in():
    major, minor = torch.cuda.get_device_capability(0)
    assert f"sm_{major}{minor}" in torch.cuda.get_arch_list()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA GPU")
def test_cudnn_convolution_runs():
    conv = torch.nn.Conv2d(3, 8, 3).cuda()
    with torch.no_grad():
        out = conv(torch.randn(1, 3, 64, 64, device="cuda"))
    assert out.shape == (1, 8, 62, 62)
