"""Run a reproducible Archive demo in a fresh temporary directory."""

import argparse
import json
from math import ceil
import random
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from memorybatter.archive import Archive


EPOCH = 1700000000


def records(start, size, dimension):
    rng = random.Random(start)
    for i in range(size):
        row = {"id": f"record-{i}", "text": "传感器完成例行校准，记录设备运行状态。",
               "timestamp": start + i, "clues": [f"机组-{i % 64}", "巡检"],
               "attrs": {"区域": f"车间-{i % 4}"}}
        if dimension:
            row["vector"] = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
        yield row


def summarize(times):
    ordered = sorted(times)
    return {f"p{p}_us": round(ordered[ceil(len(times) * p / 100) - 1], 2)
            for p in (50, 95, 99)}


def run(path, *, shards, rows, rounds, max_open, dimension=0, graph="hnsw", wal_only=False):
    started = perf_counter_ns()
    with Archive(path, max_open=max_open, dimension=dimension, graph=graph) as archive:
        for i in range(shards):
            archive.add_shard(f"part-{i:04d}", records(EPOCH + i * rows, rows, dimension),
                              checkpoint=not wal_only)
            print(f"{(i+1)*rows:,} records, {(perf_counter_ns()-started)/1e9:.1f}s",file=sys.stderr,flush=True)
        size = archive.stats()
        assert size["live"] == shards * rows and size["shards_total"] == shards
        assert (size["snapshot_bytes"] == 0) == wal_only
    build_seconds = (perf_counter_ns() - started) / 1e9

    def query(shard_index, group):
        start = EPOCH + rows * shard_index
        options = {"filter": {"from": start, "until": start + rows,
                              "all_clues": [f"机组-{group % min(64, rows)}"]},
                   "limit": 5, "include_text": False, "explain": False}
        if dimension:
            rng = random.Random(group)
            options["vector"] = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
        return options

    with Archive(path, max_open=max_open) as archive:
        cold, hot, engine = [], [], []
        snapshot_loads = 0
        for i in range(shards):
            options = query(i, i)
            started = perf_counter_ns()
            result = archive.search("传感器校准", **options)
            cold.append((perf_counter_ns() - started) / 1000)
            assert result["stats"]["cold_opens"] == 1
            assert result["hits"][0]["shard"] == f"part-{i:04d}"
            snapshot_loads += int(result["stats"]["shards"][f"part-{i:04d}"]["snapshot_loaded"])
            if (i + 1) % 50 == 0 or i + 1 == shards:
                print(f"verified {i + 1}/{shards} cold shards", file=sys.stderr, flush=True)
        assert snapshot_loads == (0 if wal_only else shards)
        status = archive.preload(f"part-{shards - 1:04d}")
        assert status["cache_hits"] == 1
        for i in range(rounds):
            options = query(shards - 1, i)
            started = perf_counter_ns()
            result = archive.search("传感器校准", **options)
            hot.append((perf_counter_ns() - started) / 1000)
            assert result["stats"]["cache_hits"] == 1
            engine.append(result["stats"]["engine_us"])
        recent = archive.search(limit=1)
        assert recent["hits"][0]["timestamp"] == EPOCH + shards * rows - 1
        missing = archive.search(filter={"attrs": {"区域": "不存在的车间"}})
        assert not missing["hits"]
        return {
            "catalog": size,
            "build_seconds": round(build_seconds, 3),
            "cold_snapshot_loads": snapshot_loads,
            "missing_attribute_pruned": missing["stats"]["pruned_by_attrs"],
            "cold_single_shard": dict(samples=len(cold), **summarize(cold)),
            "hot_single_shard": dict(samples=len(hot), **summarize(hot)),
            "hot_native_search_only": dict(samples=len(engine), **summarize(engine)),
            "latest_hit": recent["hits"][0],
            "latest_shards_searched": recent["stats"]["shards_searched"],
            "latest_shards_pruned": recent["stats"]["pruned_by_rank"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--rows", type=int, default=1024, help="Rows per shard")
    parser.add_argument("--rounds", type=int, default=100, help="Number of hot queries")
    parser.add_argument("--max-open", type=int, default=2)
    parser.add_argument("--graph", choices=("hnsw", "flat"), default="hnsw")
    parser.add_argument("--wal-only", action="store_true", help="skip optional per-shard snapshots")
    parser.add_argument("--dimension", type=int, default=0,
                        help="Use precomputed synthetic vectors of this size (0 disables)")
    args = parser.parse_args()
    if min(args.shards, args.rows, args.rounds, args.max_open) < 1 or args.dimension < 0:
        parser.error("counts must be positive and dimension nonnegative")
    with TemporaryDirectory(prefix="memorybatter-archive-") as path:
        print(json.dumps(run(path, **vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
