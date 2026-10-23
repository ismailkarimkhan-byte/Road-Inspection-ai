"""Tests for the range-request downloader using a fake in-memory HTTP server."""

import io
import zipfile
from pathlib import Path

import pytest

from src.data import remote_zip

URL = "http://fake.test/archive.zip"


def _make_outer_zip(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("RDD2022/readme.txt", b"hello")
        z.writestr("RDD2022/Tiny.zip", payload)
    return buf.getvalue()


class _Resp:
    def __init__(self, data: bytes, status: int = 206, total: int = 0):
        self._buf, self.status = io.BytesIO(data), status
        self.headers = {"Content-Range": f"bytes 0-0/{total}"}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeServer:
    def __init__(self, blob: bytes, fail_every: int = 0):
        self.blob, self.fail_every, self.calls = blob, fail_every, 0

    def urlopen(self, req, timeout=None):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise OSError("simulated network drop")
        lo, hi = req.headers["Range"].split("=")[1].split("-")
        return _Resp(self.blob[int(lo): int(hi) + 1], total=len(self.blob))


@pytest.fixture
def payload():
    return bytes(range(256)) * 400  # 102,400 bytes


def _patch(monkeypatch, server):
    monkeypatch.setattr(remote_zip.urllib.request, "urlopen", server.urlopen)
    monkeypatch.setattr(remote_zip.time, "sleep", lambda s: None)


def test_download_segments_and_verify(monkeypatch, tmp_path, payload):
    server = FakeServer(_make_outer_zip(payload))
    _patch(monkeypatch, server)
    dest = remote_zip.download_member("RDD2022/Tiny.zip", tmp_path / "Tiny.zip", url=URL,
                                      workers=4, segment_bytes=10_000)
    assert dest.read_bytes() == payload
    assert not (tmp_path / "Tiny.zip.segments").exists()


def test_retries_after_network_drops(monkeypatch, tmp_path, payload):
    server = FakeServer(_make_outer_zip(payload), fail_every=3)
    _patch(monkeypatch, server)
    dest = remote_zip.download_member("RDD2022/Tiny.zip", tmp_path / "Tiny.zip", url=URL,
                                      workers=2, segment_bytes=10_000)
    assert dest.read_bytes() == payload


def test_resume_uses_existing_segments(monkeypatch, tmp_path, payload):
    server = FakeServer(_make_outer_zip(payload))
    _patch(monkeypatch, server)
    seg_dir = tmp_path / "Tiny.zip.segments"
    seg_dir.mkdir()
    # Pre-place a correct, complete first segment and a partial second one.
    remote_zip._member_meta(URL, "RDD2022/Tiny.zip", seg_dir / "member.json")
    (seg_dir / "00000.bin").write_bytes(payload[:10_000])
    (seg_dir / "00001.bin").write_bytes(payload[10_000:12_000])
    calls_before = server.calls
    remote_zip.download_member("RDD2022/Tiny.zip", tmp_path / "Tiny.zip", url=URL,
                               workers=1, segment_bytes=10_000)
    assert (tmp_path / "Tiny.zip").read_bytes() == payload
    assert server.calls - calls_before == 10  # segments 1..10 only; segment 0 skipped


def test_corrupt_segment_detected_by_crc(monkeypatch, tmp_path, payload):
    server = FakeServer(_make_outer_zip(payload))
    _patch(monkeypatch, server)
    seg_dir = tmp_path / "Tiny.zip.segments"
    seg_dir.mkdir()
    remote_zip._member_meta(URL, "RDD2022/Tiny.zip", seg_dir / "member.json")
    (seg_dir / "00000.bin").write_bytes(b"\x00" * 10_000)  # wrong content, right size
    with pytest.raises(IOError, match="CRC"):
        remote_zip.download_member("RDD2022/Tiny.zip", tmp_path / "Tiny.zip", url=URL,
                                   workers=2, segment_bytes=10_000)
    assert not (tmp_path / "Tiny.zip").exists()


def test_unknown_member(monkeypatch, tmp_path, payload):
    _patch(monkeypatch, FakeServer(_make_outer_zip(payload)))
    with pytest.raises(KeyError):
        remote_zip.download_member("RDD2022/Nope.zip", tmp_path / "x.zip", url=URL)
