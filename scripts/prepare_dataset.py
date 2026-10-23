"""Convert extracted RDD2022 countries into a YOLO dataset with leakage-aware splits.

Usage:
    .venv\\Scripts\\python.exe scripts\\prepare_dataset.py --countries India --name rdd_india_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data.prepare import collect_records, split_records, write_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="output folder name under data/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    ap.add_argument("--dup-distance", type=int, default=50,
                    help="max 256-bit dHash Hamming distance treated as same location (see docs/dataset.md)")
    args = ap.parse_args()

    cfg = load_config()
    codes = [c.code for c in cfg.classes]
    extracted = cfg.path("data_raw") / "RDD2022" / "extracted"
    out = cfg.path("data_processed") / args.name

    print(f"Reading annotations for {args.countries} ...", flush=True)
    records, problems = collect_records(extracted, args.countries, codes)
    print(f"  {len(records)} annotated images", flush=True)
    print("Hashing images and assigning splits ...", flush=True)
    leakage = split_records(records, ratios=tuple(args.ratios), seed=args.seed,
                            max_distance=args.dup_distance)
    settings = {"countries": args.countries, "seed": args.seed, "ratios": list(args.ratios),
                "dup_distance": args.dup_distance, "hash_bits": 256, "classes": codes}
    summary = write_dataset(records, out, codes, problems, settings | {"residual_similarity": leakage})
    print(json.dumps({k: summary[k] for k in summary if k != "problems"}, indent=2))
    print("Problems:", {k: v["count"] for k, v in summary["problems"].items()})
    print(f"Dataset written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
