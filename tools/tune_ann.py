"""Time-bounded, single-worker ANN tuning with reproducible seed and configuration logs.

Build the benchmark first. Each trial builds an independent index and measures every
requested ef value against exhaustive cosine top-10. The tuner optimizes build and
query costs under recall and memory constraints; no user memories are read.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
# (name, rows, dimensions, clusters, noise)
CASES = [
    ("cluster96", 100000, 96, 256, 1.0),
    ("diffuse96", 30000, 96, 0, 1.0),
    ("cluster512", 20000, 512, 128, 1.2),
    ("overlap128", 60000, 128, 192, 1.75),
    ("large64", 200000, 64, 512, 1.15),
    ("diffuse384", 24000, 384, 0, 1.0),
    ("overlap512", 48000, 512, 256, 2.2),
    ("large128", 150000, 128, 512, 1.4),
]
# For every cohort first compare the profile used by the library, a space-efficient
# graph and a high-recall graph on exactly the same held-out query vectors.
INITIAL = [(16, 100), (10, 80), (24, 144), (16, 192), (12, 128), (20, 96)]
EFS = "16,24,32,48,64,80,96,128,160,192,256,320,384,512,768,1024"


def choices(trial):
    d = trial["data"]
    idx = trial["index"]
    for s in trial["search"]:
        # Prefer candidates satisfying the quality constraint. For similarly good
        # graphs, account for memory, build throughput and high-percentile latency.
        budget = s["latency"]["p95_us"] + idx["build_s"] * 1e6 / d["rows"] * .1
        budget += max(0.0, idx["bytes_per_row"] - d["dim"] * 4) * .08
        loss = max(0, .99 - s["recall_at_k"]) * 100_000
        yield dict(m=trial["config"]["m"], ef_build=trial["config"]["ef_build"], ef=s["ef"],
                   mode=s["plan"], recall=s["recall_at_k"], top1=s["top1_match"],
                   p50_us=s["latency"]["p50_us"], p95_us=s["latency"]["p95_us"],
                   p99_us=s["latency"]["p99_us"], build_s=idx["build_s"],
                   bytes_per_row=idx["bytes_per_row"], cost=budget + loss)


def rank(trials):
    groups = collections.defaultdict(list)
    for trial in trials:
        for choice in choices(trial):
            groups[(choice["m"], choice["ef_build"], choice["ef"], choice["mode"])].append(choice)
    def aggregate(items):
        row = items[0].copy()
        for k in ("recall", "top1", "p50_us", "p95_us", "p99_us", "build_s", "bytes_per_row", "cost"):
            row[k] = round(statistics.median(r[k] for r in items), 6)
        row["replicates"] = len(items)
        row["worst_recall"] = min(r["recall"] for r in items)
        return row
    return sorted((aggregate(items) for items in groups.values()),
                  key=lambda r: (r["worst_recall"] < .99, r["cost"], r["ef"]))


def propose(trials):
    if len(trials) < len(INITIAL):
        return INITIAL[len(trials)]
    tried = collections.Counter((t["config"]["m"], t["config"]["ef_build"]) for t in trials)
    ranked = rank(trials)
    best = ranked[0]
    # Alternate local refinement with fresh seeds on the best configurations.
    if len(trials) % 3:
        for row in ranked[:8]:
            m, ef = row["m"], row["ef_build"]
            for dm, de in ((-2, 0), (0, -24), (2, 0), (0, 24), (-4, -16), (4, 16)):
                config = m+dm, ef+de
                if config not in tried and 6 <= config[0] <= 32 and 48 <= config[1] <= 224:
                    return config
    finalists = list(dict.fromkeys((r["m"], r["ef_build"]) for r in ranked))[:3]
    return min(finalists, key=lambda pair: tried[pair]) if finalists else (best["m"], best["ef_build"])


def summarize(grouped, binary):
    result = {"binary_sha256": binary, "trials": sum(len(v) for v in grouped.values()), "cases": {}}
    for name, trials in grouped.items():
        ranked = rank(trials)
        if not ranked:
            continue
        base = [r for r in ranked if r["m"] == 16 and r["ef_build"] == 100 and r["ef"] == 96]
        qualified = [r for r in ranked if r["worst_recall"] >= .99 and r["replicates"] >= 2]
        result["cases"][name] = {"data": trials[0]["data"], "trials": len(trials),
            "default": base[0] if base else None, "best": ranked[0],
            "confirmed": qualified[0] if qualified else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=dt.datetime.fromisoformat, required=True,
                        help="absolute local deadline, e.g. 2026-12-30T07:30:00")
    parser.add_argument("--dir", type=Path, default=ROOT / ".bench" / "ann")
    parser.add_argument("--queries", type=int, default=256)
    parser.add_argument("--max-trials", type=int)
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / "target" / "release" / "examples" / ("vector_bench.exe" if os.name == "nt" else "vector_bench")
    version = hashlib.sha256(source.read_bytes()).hexdigest()
    binary = args.dir.resolve() / source.name
    if not binary.exists() or hashlib.sha256(binary.read_bytes()).hexdigest() != version:
        shutil.copy2(source, binary)
    log = args.dir / "trials.jsonl"
    grouped = collections.defaultdict(list)
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            trial = json.loads(line)
            if trial["binary_sha256"] == version:
                grouped[trial["case"]].append(trial)
    count = 0
    while (remaining := args.until.timestamp() - time.time()) > 0:
        if args.max_trials is not None and count >= args.max_trials:
            break
        # Short experiments near the deadline still compare all search breadths.
        available = CASES
        if remaining < 240:
            available = [c for c in CASES if c[1] <= 30000]
        if remaining < 40:
            available = [("quick64", 10000 if remaining > 10 else 2048, 64, 64, 1.5)]
        name, n, dim, clusters, noise = min(available, key=lambda c: len(grouped[c[0]]))
        if n == 2048:
            name = "quick2048"
        trials = grouped[name]
        m, ef = propose(trials)
        replicate = sum(t["config"]["m"] == m and t["config"]["ef_build"] == ef for t in trials)
        seed = 81721 + replicate * 769
        cmd = [binary, n, dim, args.queries, clusters, noise, m, ef, 10, EFS, seed]
        start = dt.datetime.now()
        print(start.isoformat(timespec="seconds"), name, m, ef, seed, flush=True)
        try:
            runner = subprocess.run(list(map(str, cmd)), capture_output=True, text=True,
                                    timeout=max(.1, remaining+1), check=True,
                                    creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except subprocess.TimeoutExpired:
            break
        trial = json.loads(runner.stdout)
        trial.update(case=name, started=start.isoformat(), finished=dt.datetime.now().isoformat(),
                     binary_sha256=version)
        with log.open("a", encoding="utf-8") as out:
            out.write(json.dumps(trial, separators=(",", ":")) + "\n")
        trials.append(trial)
        count += 1
        tmp = args.dir / "summary.pending"
        tmp.write_text(json.dumps(summarize(grouped, version), indent=2), encoding="utf-8")
        tmp.replace(args.dir / "summary.json")
    print("Finished", dt.datetime.now().isoformat(), "trials", count, flush=True)


if __name__ == "__main__":
    main()
