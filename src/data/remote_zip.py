"""Download individual members of a large remote ZIP using HTTP range requests.

RDD2022 is published as one 13 GB zip that contains one zip per country. The
server supports range requests, so we read only the zip's central directory
and then the bytes of the country we need. Downloads are resumable and
verified against the CRC-32 stored in the archive.
"""

from __future__ import annotations

import io
import json
import shutil
import struct
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

RDD2022_URL = "https://ndownloader.figshare.com/files/38030910"
LOCAL_HEADER_SIG = b"PK\x03\x04"
CHUNK = 1 << 20  # 1 MiB


def _get(url: str, start: int, end: int, timeout: float = 60, retries: int = 6) -> bytes:
    """Fetch bytes ``start..end`` (inclusive), retrying transient network errors."""
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206:
                    raise IOError(f"Server ignored range request (HTTP {r.status})")
                data = r.read()
            if len(data) != end - start + 1:
                raise OSError(f"Short read: {len(data)} of {end - start + 1} bytes")
            return data
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(min(30, 2 ** attempt))
    raise AssertionError("unreachable")


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    self.size = int(r.headers["Content-Range"].split("/")[1])
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(30, 2 ** attempt))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = _get(self.url, self.pos, end)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def list_members(url: str = RDD2022_URL) -> list[zipfile.ZipInfo]:
    """Return the archive's members by reading only its central directory."""
    raw = HTTPRangeFile(url)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=CHUNK)) as z:
        return z.infolist()


def data_offset(url: str, info: zipfile.ZipInfo) -> int:
    """Byte offset where ``info``'s data starts (after its local file header)."""
    header = _get(url, info.header_offset, info.header_offset + 29)
    if header[:4] != LOCAL_HEADER_SIG:
        raise IOError("Local file header signature not found")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return info.header_offset + 30 + name_len + extra_len


def crc32_of_file(path: Path) -> int:
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK * 8):
            crc = zlib.crc32(chunk, crc)
    return crc


def download_member(
    member_name: str,
    dest: Path,
    url: str = RDD2022_URL,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 16,
    segment_bytes: int = 8 * CHUNK,
    max_retries: int = 10,
) -> Path:
    """Download one *stored* (uncompressed) member to ``dest``.

    The figshare server throttles each connection (~5 KB/s measured), so the
    member is split into ``segment_bytes`` pieces fetched by ``workers``
    parallel connections. Each finished segment is kept on disk, so an
    interrupted run resumes where it stopped. The assembled file is verified
    against the archive's CRC-32 before it is moved into place.
    """
    dest = Path(dest)
    seg_dir = dest.with_name(dest.name + ".segments")
    seg_dir.mkdir(parents=True, exist_ok=True)
    meta = _member_meta(url, member_name, seg_dir / "member.json")
    size, crc, start = meta["file_size"], meta["crc"], meta["data_offset"]

    if dest.exists() and dest.stat().st_size == size and crc32_of_file(dest) == crc:
        return dest  # already downloaded and verified

    segments = [(i, off, min(off + segment_bytes, size)) for i, off in
                enumerate(range(0, size, segment_bytes))]
    done_bytes = 0
    lock = threading.Lock()

    def fetch(seg: tuple[int, int, int]) -> None:
        nonlocal done_bytes
        idx, lo, hi = seg
        path = seg_dir / f"{idx:05d}.bin"
        have = path.stat().st_size if path.exists() else 0
        if have > hi - lo:
            path.unlink()
            have = 0
        failures = 0
        while have < hi - lo:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start + lo + have}-{start + hi - 1}"}
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                    if r.status != 206:
                        raise IOError(f"Server ignored range request (HTTP {r.status})")
                    while data := r.read(64 * 1024):
                        f.write(data)
                        have += len(data)
                        with lock:
                            done_bytes += len(data)
                        failures = 0
            except OSError:
                failures += 1
                if failures >= max_retries:
                    raise
                time.sleep(min(30, 2 ** failures))

    # Count bytes already on disk from a previous run.
    for idx, lo, hi in segments:
        p = seg_dir / f"{idx:05d}.bin"
        if p.exists():
            done_bytes += min(p.stat().st_size, hi - lo)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, s) for s in segments]
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, timeout=10)
            for fut in finished:
                fut.result()  # re-raise worker errors
            if progress:
                progress(done_bytes, size)

    part = dest.with_name(dest.name + ".part")
    with open(part, "wb") as out:
        for idx, _, _ in segments:
            out.write((seg_dir / f"{idx:05d}.bin").read_bytes())
    if part.stat().st_size != size or crc32_of_file(part) != crc:
        part.unlink()
        raise IOError("Assembled file failed size/CRC check; segments kept for inspection")
    part.replace(dest)
    shutil.rmtree(seg_dir)
    return dest


def _member_meta(url: str, member_name: str, cache: Path) -> dict:
    """Location and checksum of a member, cached because reading the remote index is slow."""
    if cache.exists():
        meta = json.loads(cache.read_text(encoding="utf-8"))
        if meta.get("name") == member_name and meta.get("url") == url:
            return meta
    infos = {i.filename: i for i in list_members(url)}
    if member_name not in infos:
        raise KeyError(f"{member_name!r} not in archive")
    info = infos[member_name]
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Only stored (uncompressed) members are supported")
    meta = {"url": url, "name": member_name, "file_size": info.file_size,
            "crc": info.CRC, "data_offset": data_offset(url, info)}
    cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
