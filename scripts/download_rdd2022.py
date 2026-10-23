"""Download and extract selected RDD2022 country subsets.

Usage:
    .venv\\Scripts\\python.exe scripts\\download_rdd2022.py India [Japan ...]
    .venv\\Scripts\\python.exe scripts\\download_rdd2022.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data.remote_zip import download_member, list_members  # noqa: E402


def safe_extract(zip_path: Path, dest: Path) -> int:
    """Extract ``zip_path`` into ``dest``, refusing entries that escape ``dest``."""
    dest = dest.resolve()
    count = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if dest not in target.parents and target != dest:
                raise ValueError(f"Unsafe path in archive: {info.filename!r}")
        z.extractall(dest)
        count = sum(1 for i in z.infolist() if not i.is_dir())
    return count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("countries", nargs="*")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list or not args.countries:
        for i in list_members():
            print(f"{i.filename:35s} {i.file_size / 1e9:6.2f} GB")
        return 0

    raw_root = load_config().path("data_raw") / "RDD2022"
    for country in args.countries:
        zip_dest = raw_root / "zips" / f"{country}.zip"
        t0, last = time.time(), [0.0]

        def progress(done: int, total: int) -> None:
            if time.time() - last[0] > 10 or done == total:
                last[0] = time.time()
                rate = done / max(time.time() - t0, 1e-6) / 1e6
                print(f"  {country}: {done / 1e6:7.1f}/{total / 1e6:.1f} MB ({rate:.2f} MB/s)", flush=True)

        print(f"Downloading {country} ...", flush=True)
        download_member(f"RDD2022/{country}.zip", zip_dest, progress=progress)
        print(f"  CRC verified: {zip_dest}", flush=True)
        n = safe_extract(zip_dest, raw_root / "extracted")
        print(f"  Extracted {n} files to {raw_root / 'extracted'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
