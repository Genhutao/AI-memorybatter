"""Evaluate Chinese relevance. Automatic weight sweeps are restricted to the development set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import Encoder, MemoryDB  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentiles(samples):
    values = sorted(samples)
    return {f"p{pct}_us": round(values[(len(values)*pct+99)//100 - 1], 2) for pct in (50, 95, 99)}


def metrics(ranks):
    return {"top1": sum(r == 1 for r in ranks), "top3": sum(r <= 3 for r in ranks),
            "top5": sum(r <= 5 for r in ranks), "count": len(ranks),
            "mrr": round(sum(1/r for r in ranks) / len(ranks), 6)}


def evaluate(split: str, tune: bool, timing: bool):
    if split != "dev" and tune:
        raise ValueError("tuning is permitted only on the development set")
    prefix = {"dev": "semantic", "holdout": "semantic_holdout", "blind": "blind"}[split]
    documents = rows(ROOT / "data" / (prefix + "_memories.jsonl"))
    queries = rows(ROOT / "data" / (prefix + "_queries.jsonl"))
    assert len({d["id"] for d in documents}) == len(documents)
    assert all(set(q["relevant"]) <= {d["id"] for d in documents} for q in queries)
    encoder = Encoder()
    doc_vectors = encoder.encode([d["text"] for d in documents])
    query_vectors = encoder.encode([q["text"] for q in queries], query=True)
    report = {"split": split, "documents": len(documents), "queries": len(queries),
              "model": encoder.model_id, "profiles": {}}
    with MemoryDB(dimension=encoder.dimension) as db:
        db.apply(upsert=[dict(d, vector=v) for d, v in zip(documents, doc_vectors)])
        configs = {"lexical": (False, True, None), "semantic": (True, False, None),
                   "linear": (True, True, None),
                   "hybrid": (True, True, None)}
        if tune:
            for i in range(1, 40):
                configs[f"lexical_weight_{i/40:.3f}"] = (True, True, {"semantic": 1 - i/40,
                                                                     "lexical": i/40})
        for profile, (sem, lex, weights) in configs.items():
            ranks = []
            engine_us = []
            for q, vector in zip(queries, query_vectors):
                kwargs = dict(mode="exact", limit=len(documents), explain=False, include_text=False)
                if sem:
                    kwargs["vector"] = vector
                if weights is not None:
                    kwargs["weights"] = weights
                if profile == "linear":
                    kwargs["fusion"] = "linear"
                res = db.search(q["text"] if lex else "", **kwargs)
                engine_us.append(res["stats"]["elapsed_us"])
                ranks.append(next((r for r, hit in enumerate(res["hits"], 1)
                                   if hit["id"] in q["relevant"]), float("inf")))
            report["profiles"][profile] = {**metrics(ranks), "full_ranking": percentiles(engine_us)}
            kinds = sorted({q["kind"] for q in queries if "kind" in q})
            if kinds:
                report["profiles"][profile]["by_kind"] = {
                    kind: metrics([r for q, r in zip(queries, ranks) if q.get("kind") == kind])
                    for kind in kinds
                }
        if tune:
            report["selected"] = max(configs, key=lambda key: (
                report["profiles"][key]["top1"], report["profiles"][key]["mrr"]))
        if timing:
            with MemoryDB(encoder=encoder) as client:
                client.apply(upsert=[dict(d, vector=v) for d, v in zip(documents, doc_vectors)])
                encoder.clear_cache()
                for run in ("uncached", "cached"):
                    elapsed, core, ranks = [], [], []
                    for q in queries:
                        start = time.perf_counter_ns()
                        res = client.search(q["text"], limit=5)
                        elapsed.append((time.perf_counter_ns()-start)/1000)
                        core.append(res["stats"]["elapsed_us"])
                        ranks.append(next((r for r, hit in enumerate(res["hits"], 1)
                                           if hit["id"] in q["relevant"]), float("inf")))
                    report[run] = {"end_to_end": percentiles(elapsed), "core": percentiles(core),
                                   "top1": ranks.count(1), "top5": sum(r <= 5 for r in ranks)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout", "blind"], default="dev")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.split, args.tune, args.timing), indent=2))
