"""Run the native hybrid benchmark and record the worker's peak working set.

This optional measurement harness uses psutil. Build the release example first.
The benchmark generates synthetic records and held-out queries in memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "release" / "examples" / ("hybrid_bench.exe" if os.name == "nt" else "hybrid_bench")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--rows", type=int, default=1000000)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--queries", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=1, help="timed passes per held-out query")
    parser.add_argument("--groups", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=93141)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--profiles", default="0:64,64:32,96:64,160:96,256:128,384:160,512:192")
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / ".bench" / "resident.jsonl")
    args = parser.parse_args()
    command = [args.binary.resolve(), args.rows, args.dimension, args.queries,
               args.groups, args.seed, args.noise, args.profiles, args.m, args.ef_construction,
               args.rounds]
    if args.rounds < 1 or args.queries < 1:
        parser.error("rounds and queries must be positive")
    if args.output.resolve() == args.binary.resolve():
        parser.error("output must be a data file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    peak = 0
    begin = time.perf_counter()
    with args.output.open("wb") as out, subprocess.Popen([str(x) for x in command], stdout=out) as worker:
        process = psutil.Process(worker.pid)
        while worker.poll() is None:
            try:
                memory = process.memory_info()
                peak = max(peak, getattr(memory, "peak_wset", memory.rss))
            except psutil.NoSuchProcess:
                break
            try:
                worker.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        status = worker.wait()
        if status:
            raise SystemExit(status)
    data = [json.loads(line) for line in args.output.read_bytes().splitlines()]
    assert data[0]["stats"]["live"] == args.rows
    assert data[0].get("rounds", 1) == args.rounds
    assert data[-1]["kind"] == "timeline" and data[-1]["stage"] == "result"
    assert all(sum(r["plans"].values()) == args.queries * args.rounds for r in data if r["stage"] == "result")
    resources = {"stage": "resources", "peak_working_set_bytes": peak,
                 "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                 "wall_seconds": round(time.perf_counter() - begin, 3)}
    with args.output.open("a", encoding="utf-8") as out:
        out.write(json.dumps(resources) + "\n")
    print(json.dumps(resources))


if __name__ == "__main__":
    main()
