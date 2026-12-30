"""Measure Python input transport and archive routing against the same native build."""
from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import Archive, MemoryDB  # noqa: E402
from memorybatter.client import _encode  # noqa: E402


def summary(values):
    values = sorted(values)
    return {f"p{n}_us": round(values[ceil(len(values)*n/100) - 1], 2) for n in (50, 95, 99)}


def transport(rows=512, queries=128, dimension=512, repeats=8):
    rng = random.Random(827)
    def vector():
        return [rng.uniform(-1, 1) for _ in range(dimension)]
    docs = [{"id": str(i), "text": f"交接记录 {i}", "vector": vector()} for i in range(rows)]
    requests = [{"vector": vector(), "limit": 5, "include_text": False, "explain": False}
                for _ in range(queries)]
    batch = {"upsert": docs, "delete": []}
    size = {"json": len(_encode({"op": "apply", "batch": batch}))}
    times = {kind: {"apply": [], "search_many": []} for kind in ("json", "f32")}
    for repeat in range(repeats + 1):
        reference = None
        order = ("json", "f32") if repeat % 2 else ("f32", "json")
        for kind in order:
            with MemoryDB(dimension=dimension, graph="flat") as db:
                if kind == "f32" and "f32" not in size:
                    copies = [dict(d) for d in docs]
                    packed = db._pack(copies)
                    size["f32"] = len(_encode({"op": "apply", "batch": {"upsert": copies, "delete": []},
                                                "vector_rows": packed["vector_rows"]})) + rows * dimension * 4
                start = perf_counter_ns()
                if kind == "json":
                    db._call("apply", batch=batch)
                else:
                    db.apply(upsert=docs)
                end = perf_counter_ns()
                result = (db._call("search_many", queries=requests)
                          if kind == "json" else db.search_many(requests))
                finish = perf_counter_ns()
                if repeat:
                    times[kind]["apply"].append((end - start)/1000)
                    times[kind]["search_many"].append((finish - end)/1000)
                hits = [item["hits"] for item in result]
                if reference is not None:
                    assert hits == reference
                reference = hits
    return {"rows": rows, "queries": queries, "dimension": dimension, "repeats": repeats,
            "apply_input_bytes": size, "same_hits_and_scores": True,
            "batch": {kind: {op: summary(v) for op, v in d.items()} for kind, d in times.items()}}


def routing(directory, shards=128, per_shard=16, samples=512):
    with Archive(directory, graph="flat", max_open=2) as db:
        for i in range(shards):
            rows = [{"id": str(j), "timestamp": i * 100 + j, "text": "已完成验收",
                     "clues": [f"项目-{i}", "验收"], "tags": [f"部门-{i%8}"]}
                    for j in range(per_shard)]
            db.add_shard(f"s{i:04d}", rows, checkpoint=False)
    results = {}
    with Archive(directory, max_open=2) as db:
        def request(i):
            return dict(filter={"all_clues": [f"项目-{i}", "验收"], "any_tags": [f"部门-{i%8}"]}, limit=1)
        cold, counts = [], []
        for i in range(shards):
            options = request(i)
            start = perf_counter_ns()
            hit = db.search(**options)
            cold.append((perf_counter_ns() - start) / 1000)
            assert hit["hits"][0]["timestamp"] == i * 100 + per_shard - 1
            counts.append(hit["stats"]["pruned_by_labels"])
        results["label_cold"] = {"samples": shards, "min_pruned": min(counts), **summary(cold)}
        cases = {"label_hot": request(shards - 1), "latest": {"limit": 1},
                 "absent": {"filter": {"all_tags": ["不存在"]}, "limit": 1}}
        for kind, options in cases.items():
            db.search(**options)
            elapsed, opened, visited = [], [], []
            for _ in range(samples):
                start = perf_counter_ns()
                hit = db.search(**options)
                elapsed.append((perf_counter_ns() - start) / 1000)
                opened.append(hit["stats"]["cold_opens"])
                visited.append(hit["stats"]["shards_searched"])
                if kind == "absent":
                    assert not hit["hits"]
                else:
                    assert hit["hits"][0]["timestamp"] == (shards - 1)*100 + per_shard - 1
            results[kind] = {"samples": samples, "max_opened": max(opened),
                             "max_visited": max(visited), **summary(elapsed)}
    return {"shards": shards, "rows_per_shard": per_shard, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    work = ROOT / ".bench"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        report = {"transport": transport(), "routing": routing(tmp)}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
