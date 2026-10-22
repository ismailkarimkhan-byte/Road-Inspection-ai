"""Device selection tests use a fake torch module, so no GPU is needed."""

import pytest

from src.detection.device import select_device


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def __matmul__(self, other):
        return _FakeTensor(self.value)

    def sum(self):
        return self

    def item(self):
        return self.value


class _FakeCuda:
    def __init__(self, available, count=1, fail=False):
        self._available, self._count, self._fail = available, count, fail

    def is_available(self):
        return self._available

    def device_count(self):
        return self._count

    def get_device_name(self, index):
        return "Fake GPU"


class FakeTorch:
    def __init__(self, available=True, count=1, fail=False, result=512.0):
        self.cuda = _FakeCuda(available, count)
        self._fail, self._result = fail, result

    def ones(self, shape, device):
        if self._fail:
            raise RuntimeError("no kernel image is available for execution on the device")
        return _FakeTensor(self._result)


def test_cpu_requested():
    info = select_device("cpu", torch_module=FakeTorch())
    assert info.device == "cpu"


def test_auto_uses_working_gpu():
    info = select_device("auto", torch_module=FakeTorch())
    assert info.device == "cuda:0"
    assert info.name == "Fake GPU"


def test_unavailable_gpu_falls_back_to_cpu():
    info = select_device("cuda", torch_module=FakeTorch(available=False))
    assert info.device == "cpu"
    assert "not available" in info.reason


def test_unsupported_architecture_falls_back_to_cpu():
    # Simulates a PyTorch build without kernels for an old GPU (e.g. Pascal).
    info = select_device("auto", torch_module=FakeTorch(fail=True))
    assert info.device == "cpu"
    assert "no kernel image" in info.reason


def test_wrong_result_falls_back_to_cpu():
    info = select_device("auto", torch_module=FakeTorch(result=0.0))
    assert info.device == "cpu"


def test_missing_device_index_falls_back():
    info = select_device("cuda:3", torch_module=FakeTorch(count=1))
    assert info.device == "cpu"


def test_invalid_preference_raises():
    with pytest.raises(ValueError):
        select_device("tpu", torch_module=FakeTorch())
