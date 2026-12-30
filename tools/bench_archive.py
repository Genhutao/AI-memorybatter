"""Run a single-worker capacity experiment in a fresh, temporary archive.

Point --work at a local disk. Intermediate shards are removed by TemporaryDirectory.
psutil, when installed, adds the peak working set of the entire Python process.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from archive_demo import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / ".bench")
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--rows", type=int, default=50000)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--max-open", type=int, default=2)
    parser.add_argument("--graph", choices=("hnsw", "flat"), default="hnsw")
    parser.add_argument("--wal-only", action="store_true", help="skip optional per-shard snapshots")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.shards, args.rows, args.rounds, args.max_open) < 1 or args.dimension < 0:
        parser.error("counts must be positive and dimension nonnegative")
    args.work.mkdir(exist_ok=True, parents=True)
    options = vars(args).copy()
    options.pop("work")
    options.pop("output")
    print("archive test", options, file=sys.stderr, flush=True)
    cpu = time.process_time()
    with tempfile.TemporaryDirectory(prefix="capacity-", dir=args.work) as directory:
        report = run(directory, **options)
        report["data"] = options
        report["cpu_seconds"] = round(time.process_time()-cpu, 3)
        report["disk_bytes"] = sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())
        try:
            import psutil
            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            if peak is not None:
                report["peak_working_set_bytes"] = peak
        except ImportError:
            pass
    payload = json.dumps(report, ensure_ascii=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
