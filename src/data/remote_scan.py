"""Read annotation XMLs inside a country zip that is itself inside the remote RDD2022 zip.

Used to measure class distributions of countries *before* deciding to download
their images. Only the small XML entries are fetched (one range request each).
"""

from __future__ import annotations

import io
import random
import struct
import zipfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from src.data.remote_zip import RDD2022_URL, HTTPRangeFile, _get, _member_meta


class _Window(io.RawIOBase):
    """Expose bytes [base, base+size) of a remote file as a seekable file."""

    def __init__(self, raw: HTTPRangeFile, base: int, size: int):
        self.raw, self.base, self.size, self.pos = raw, base, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        self.raw.seek(self.base + self.pos)
        data = self.raw.read(n)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def inner_entries(member_name: str, cache_dir, url: str = RDD2022_URL) -> tuple[int, list[zipfile.ZipInfo]]:
    """Return (absolute data offset of the inner zip, entries of the inner zip)."""
    meta = _member_meta(url, member_name, cache_dir / f"{member_name.replace('/', '_')}.json")
    window = _Window(HTTPRangeFile(url), meta["data_offset"], meta["file_size"])
    with zipfile.ZipFile(io.BufferedReader(window, buffer_size=256 * 1024)) as z:
        return meta["data_offset"], z.infolist()


def _read_entry(url: str, inner_base: int, info: zipfile.ZipInfo) -> bytes:
    start = inner_base + info.header_offset
    # Local header (30 bytes) + name + extra field (unknown length, allow 1 KiB) + data.
    blob = _get(url, start, start + 30 + len(info.filename.encode()) + 1024 + info.compress_size - 1)
    if blob[:4] != b"PK\x03\x04":
        raise IOError(f"Bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    data = blob[30 + name_len + extra_len: 30 + name_len + extra_len + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        out = data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompressobj(-15).decompress(data)
    else:
        raise ValueError(f"Unsupported compression {info.compress_type}")
    if zlib.crc32(out) != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    return out


def iter_xmls(member_name: str, cache_dir, sample: int | None = None, seed: int = 0,
              workers: int = 16, url: str = RDD2022_URL) -> Iterator[tuple[str, bytes]]:
    """Yield (filename, xml bytes) for the training XMLs of one country zip."""
    base, entries = inner_entries(member_name, cache_dir, url)
    xmls = [e for e in entries if e.filename.endswith(".xml") and "/annotations/" in e.filename]
    if sample is not None and sample < len(xmls):
        xmls = random.Random(seed).sample(xmls, sample)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from zip((e.filename for e in xmls), pool.map(lambda e: _read_entry(url, base, e), xmls))
