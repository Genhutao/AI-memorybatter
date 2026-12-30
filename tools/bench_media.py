"""Measure real multi-page file ingestion and visual matching on generated RGB grids.

These are synthetic page patterns, not a test of natural-language understanding.
The index is closed and reopened before timing. Use --keep for a reusable corpus.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import MediaDB  # noqa: E402


def _pct(values):
    values = sorted(values)
    return {"samples": len(values), **{f"p{p}_us": round(values[(len(values)*p+99)//100-1], 1)
                                      for p in (50, 95, 99)}}


def _make(path, index, pages, seed):
    from PIL import Image
    rng = random.Random(seed + index)
    images = [Image.frombytes("RGB", (8, 8), rng.randbytes(192)).resize((32, 32), Image.Resampling.NEAREST)
              for _ in range(pages)]
    images[0].save(path, save_all=True, append_images=images[1:], compression="raw")


def _probe(path, page):
    from PIL import Image
    # Avoid thousands of tiny TIFF directory reads on non-local filesystems.
    with Image.open(BytesIO(path.read_bytes())) as source:
        source.seek(page)
        converted = BytesIO()
        source.resize((48, 48), Image.Resampling.BILINEAR).save(converted, format="JPEG", quality=75)
    converted.seek(0)
    with Image.open(converted) as image:
        return image.convert("RGB")


def build(base, files, pages, seed, graph):
    root = base / "images.mbdb"
    load_start = time.perf_counter()
    with MediaDB(root, graph=graph) as db:
        for index in range(files):
            file = base / f"page-{index:05}.tif"
            _make(file, index, pages, seed)
            result = db.index_file(file, source_id=str(index), batch_size=128, timestamp=1_700_000_000+index,
                                   clues=[f"group-{index % 8}"])
            assert result["images"] == pages and result["parts"] == pages
            if index % 10 == 0 or index + 1 == files:
                print(f"Indexed {(index+1)*pages:,}/{files*pages:,}", file=sys.stderr, flush=True)
        db.checkpoint()
        return time.perf_counter() - load_start


def run(base, files, pages, queries, rounds, seed, *, reuse=False, compare=False, graph="hnsw",
        query_seed=None, batch_size=16):
    import psutil
    from PIL import __version__ as pillow
    root = base / "images.mbdb"
    info = base / "benchmark.json"
    config = {"files": files, "pages": pages, "seed": seed, "pillow": pillow}
    if reuse:
        stored = json.loads(info.read_bytes())
        if stored["config"] != config or not (root / "media.sqlite3").is_file():
            raise ValueError("The retained test corpus does not match this configuration")
        duration = stored["build_seconds"]
    else:
        duration = build(base, files, pages, seed, graph)
        info.write_text(json.dumps({"config": config, "build_seconds": duration, "built_as": graph}))
    built_as = json.loads(info.read_bytes()).get("built_as", "hnsw")
    # Reuse the identical file generations. A graph switch derives its own
    # indexes from the immutable f32 log before measuring a fresh snapshot open.
    if reuse:
        with MediaDB(root, graph=graph) as db:
            if not db.stats()["visual"]["snapshot_loaded"] or not db.stats()["text"]["snapshot_loaded"]:
                db.checkpoint()
    start = time.perf_counter()
    with MediaDB(root, graph=graph) as db:
        reload_time = time.perf_counter() - start
        details = db.stats()
        assert details["visual"]["snapshot_loaded"] and details["text"]["snapshot_loaded"]
        assert details["parts"] == files * pages == details["images"]
        samples = []
        query_seed = seed * 31 if query_seed is None else query_seed
        for n in random.Random(query_seed).sample(range(files*pages), queries):
            index, page = divmod(n, pages)
            query = _probe(base / f"page-{index:05}.tif", page)
            vector = db.image_vector(query)
            samples.append((vector, str(index), page+1))
        cases = {}
        for filtered in (False, True):
            expected = []
            requests = []
            for vector, source_id, page in samples:
                params = {"visual_vector": vector, "limit": 5}
                if filtered:
                    params.update(source_id=source_id, filter={"ranges": {
                        "mb.page": {"gte": max(1, page-60), "lt": page+61}}})
                exact = db.search(mode="exact", **params)
                expected.append([h["id"] for h in exact["hits"]])
                requests.append(params)
            modes = {"file_and_page_range" if filtered else "all": {}}
            if compare and not filtered:
                modes.update({f"ef-{ef}": {"mode": "fast", "ef": ef}
                              for ef in (96, 192, 384, 768, 1536)})
                modes["exact"] = {"mode": "exact"}
            if not filtered and batch_size > 1:
                modes["batch"] = {}
            for label, settings in modes.items():
                width = batch_size if label == "batch" else 1
                if width > 1:
                    db.search_vectors([v for v, _, _ in samples[:width]], limit=5)
                else:
                    for params in requests[:8]:
                        db.search(**params, **settings)
                elapsed, native, plans = [], [], {}
                found = correct = hits = measured = 0
                psutil.cpu_percent()
                for _ in range(rounds):
                    for first in range(0, len(samples), width):
                        stop = first + width
                        group = samples[first:stop]
                        begin = time.perf_counter_ns()
                        if width == 1:
                            results = [db.search(**requests[first], **settings)]
                        else:
                            results = db.search_vectors([v for v, _, _ in group], limit=5)
                        elapsed.append((time.perf_counter_ns()-begin)/1000/len(group))
                        native.append(sum(r["stats"]["engine_us"] for r in results)/len(group))
                        for answer, reference, (_, src, page) in zip(results, expected[first:stop], group, strict=True):
                            measured += 1
                            plan = answer["stats"]["channels"]["visual"]["plan"]
                            plans[plan] = plans.get(plan, 0) + 1
                            ids = [h["id"] for h in answer["hits"]]
                            found += len(set(ids) & set(reference))
                            hits += len(reference)
                            top = answer["hits"][0]
                            correct += int((top["source"]["id"], top["location"]["page"]) == (src, page))
                cases[label] = {"system_cpu_percent": psutil.cpu_percent(), "batch_size": width,
                                "queries": measured, "end_to_end": _pct(elapsed), "native": _pct(native),
                                "plans": plans, "recall_at_5": found/hits, "top1_source_page": correct/measured}
                print(label, cases[label], file=sys.stderr, flush=True)
        memory = psutil.Process().memory_info()
        return {"files": files, "pages_per_file": pages, "pages": files*pages,
                "pillow": pillow, "seed": seed, "query_seed": query_seed, "queries": queries, "rounds": rounds,
                "visual_dimension": details["visual"]["dimension"], "graph": details["visual"]["graph"],
                "build_and_checkpoint_seconds": round(duration, 3), "reopen_seconds": round(reload_time, 3),
                "reused_corpus": reuse, "original_graph": built_as, "measured_graph": graph,
                "vector_index_bytes": details["visual"]["vector_index_bytes"],
                "index_bytes": sum(f.stat().st_size for f in root.rglob("*") if f.is_file()),
                "peak_working_set_bytes": getattr(memory, "peak_wset", None), "measurements": cases}


def repeat_cache(base, report, budget):
    """Separate instance after the uncached comparison. Never mix cache hits into ANN times."""
    import psutil
    files, pages = report["files"], report["pages_per_file"]
    samples = random.Random(report["query_seed"]).sample(range(files*pages), report["queries"])
    with MediaDB(base / "images.mbdb", graph=report["measured_graph"], cache_bytes=budget) as db:
        requests = []
        for n in samples:
            index, page = divmod(n, pages)
            vector = db.image_vector(_probe(base / f"page-{index:05}.tif", page))
            first = db.search(visual_vector=vector, limit=5)
            requests.append((vector, first["hits"]))
        timings, hits = [], 0
        psutil.cpu_percent()
        for _ in range(report["rounds"]):
            for vector, original in requests:
                start = time.perf_counter_ns()
                answer = db.search(visual_vector=vector, limit=5)
                timings.append((time.perf_counter_ns() - start) / 1000)
                assert original == answer["hits"]
                hits += answer["stats"]["cache_hit"]
        report["repeat_cache"] = {"system_cpu_percent": psutil.cpu_percent(), "end_to_end": _pct(timings),
                                  "hits": hits, **db.stats()["result_cache"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=200)
    parser.add_argument("--pages", type=int, default=500)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=46177)
    parser.add_argument("--query-seed", type=int, help="independent probe sample, default 31 times seed")
    parser.add_argument("--batch-size", default=16, type=int, choices=range(1, 17),
                        help="also report amortized cost for this many queries per batch, 1 disables")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", action="store_true", help="also measure five fixed ef widths and exact search")
    parser.add_argument("--graph", choices=("hnsw", "sq4", "flat"), default="hnsw")
    parser.add_argument("--cache-mib", type=int, default=0,
                        help="measure repeated queries in an independent result-cache run after normal search")
    retained = parser.add_mutually_exclusive_group()
    retained.add_argument("--keep", type=Path, help="build into a new directory for repeated runs")
    retained.add_argument("--reuse", type=Path, help="measure a corpus from --keep")
    args = parser.parse_args()
    if min(args.files, args.pages, args.queries, args.rounds) <= 0 or args.queries > args.files*args.pages:
        parser.error("Counts must be positive, with queries <= files * pages")
    if args.cache_mib < 0:
        parser.error("Cache budget cannot be negative")
    tmp = ROOT / ".bench"
    tmp.mkdir(exist_ok=True)
    if args.keep or args.reuse:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=False)
        result = run(args.keep or args.reuse, args.files, args.pages, args.queries, args.rounds, args.seed,
                     reuse=bool(args.reuse), compare=args.compare, graph=args.graph,
                     query_seed=args.query_seed, batch_size=args.batch_size)
        if args.cache_mib:
            repeat_cache(args.keep or args.reuse, result, args.cache_mib << 20)
    else:
        with tempfile.TemporaryDirectory(dir=tmp) as temp:
            result = run(Path(temp), args.files, args.pages, args.queries, args.rounds, args.seed,
                         compare=args.compare, graph=args.graph, query_seed=args.query_seed, batch_size=args.batch_size)
            if args.cache_mib:
                repeat_cache(Path(temp), result, args.cache_mib << 20)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf8", newline="\n")
    print(payload)
