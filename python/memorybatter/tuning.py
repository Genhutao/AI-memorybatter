"""Local tuning of query-time settings against a stable database generation."""
from __future__ import annotations

from typing import Iterable, Mapping

from .client import MemoryDB, MemoryDBError


def _latency(samples):
    ordered = sorted(samples)
    return {f"p{p}_us": ordered[(p * len(ordered) + 99) // 100 - 1] for p in (50, 95, 99)}


def calibrate(db: MemoryDB, queries: Iterable[Mapping], *, k: int = 10,
              recall_target: float = 0.99, rounds: int = 3,
              profiles: Iterable[Mapping] | None = None) -> dict:
    """Select the lowest native P95 meeting mean Recall@k on example queries.

    Uses the same scoring function in exhaustive mode as the reference. This
    measures candidate recall, not relevance to an external human label. The
    caller can save the returned settings and pass them to search explicitly.
    No records, queries or learned settings are persisted by this function.
    """
    if not isinstance(db, MemoryDB):
        raise TypeError("calibrate requires one MemoryDB")
    if type(k) is not int or not 1 <= k <= 10000:
        raise ValueError("k must be an integer between 1 and 10000")
    if type(rounds) is not int or rounds < 1 or not 0 < recall_target <= 1:
        raise ValueError("rounds must be positive and recall_target must be in (0, 1]")
    rows = [dict(q) for q in queries]
    if not rows:
        raise ValueError("supply representative queries")
    forbidden = {"limit", "offset", "ef", "candidates", "mode"}
    if any(q.keys() & forbidden for q in rows):
        raise ValueError("calibrate controls limit, offset, ef, candidates and mode")
    rows = db._prepare(rows, query=True, binary=True)
    version = db.stats()["version"]
    reference = {"mode": "exact"}
    if profiles is None:
        configs = [
            {"mode": "auto", "ef": 0, "candidates": 64},
            *[{"mode": "fast", "ef": ef, "candidates": candidates}
              for ef, candidates in ((32, 24), (64, 32), (96, 64), (160, 96), (256, 128), (384, 192))],
        ]
    else:
        configs = [dict(config) for config in profiles]
        if any(config.keys() - {"ef", "mode", "candidates"} for config in configs):
            raise ValueError("profiles only control mode, ef and candidates")
    configs.append(reference)

    def evaluate(row, config):
        result = db.search(**row, **config, limit=k)
        stats = result["stats"]
        if stats["version"] != version:
            raise MemoryDBError("database changed during calibration, rerun on a stable version")
        return [h["id"] for h in result["hits"]], stats["elapsed_us"]

    truth = [evaluate(row, reference)[0] for row in rows]
    nonempty = sum(bool(ids) for ids in truth)
    if not nonempty:
        raise ValueError("none of the calibration queries has a matching record")
    samples = [[] for _ in configs]
    recalls = [[] for _ in configs]
    top1 = [0 for _ in configs]
    # Interleave profiles to avoid giving the first or last one all the cache
    # benefits. Round zero warms the paths and checks ranking, outside timing.
    for repeat in range(rounds + 1):
        for i, (row, expected) in enumerate(zip(rows, truth)):
            for j in range(len(configs)):
                index = (j + i + repeat) % len(configs)
                actual, elapsed = evaluate(row, configs[index])
                if repeat:
                    samples[index].append(elapsed)
                elif expected:
                    recalls[index].append(len(set(actual).intersection(expected)) / len(expected))
                    top1[index] += int(actual[:1] == expected[:1])
                elif actual:
                    raise MemoryDBError("approximate retrieval returned hits for an empty reference")
    results = []
    for config, times, rates, first in zip(configs, samples, recalls, top1):
        results.append({"settings": config, "recall_at_k": sum(rates)/nonempty,
                        "worst_recall": min(rates), "top1_match": first/nonempty,
                        **_latency(times)})
    eligible = [r for r in results if r["recall_at_k"] >= recall_target]
    best = min(eligible, key=lambda r: (r["p95_us"], -r["recall_at_k"], r["p50_us"]))
    return {"version": version, "k": k, "queries": len(rows), "nonempty": nonempty,
            "rounds": rounds, "recall_target": recall_target, "profiles": results,
            "recommended": best["settings"].copy()}
