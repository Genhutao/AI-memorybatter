"""Offline, supervised calibration of the fusion policy on user-judged queries."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import fsum, log2

from .client import MemoryDB, MemoryDBError


def _labels(value) -> dict[str, int]:
    if isinstance(value, Mapping):
        labels = dict(value)
    elif isinstance(value, (list, tuple, set, frozenset)):
        labels = {item: 1 for item in value}
    else:
        raise ValueError("relevant requires a list of IDs or an ID-to-grade mapping")
    if not labels or any(not isinstance(k, str) or not k.strip() or type(v) is not int
                         or not 1 <= v <= 5 for k, v in labels.items()):
        raise ValueError("each example needs relevant IDs with integer grades from 1 to 5")
    return labels


def _prepare_examples(db, examples, seen):
    queries, judgments = [], []
    controlled = {"weights", "fusion", "mode", "limit", "offset", "min_score",
                  "ef", "candidates", "include_text", "explain"}
    for record in examples:
        if (not isinstance(record, Mapping) or set(record) != {"query", "relevant"}
                or not isinstance(record["query"], Mapping)):
            raise ValueError("an example must contain query and relevant")
        q = dict(record["query"])
        if q.keys() & controlled:
            raise ValueError("supply retrieval signals in query and ranking settings in profiles")
        labels = _labels(record["relevant"])
        for key in labels:
            if key not in seen:
                if db.get(key) is None:
                    raise ValueError(f"unknown relevant ID: {key}")
                seen.add(key)
        queries.append(q)
        judgments.append(labels)
    if not queries:
        raise ValueError("supply at least one labeled query per evaluation set")
    prepared = db._prepare(queries, query=True, binary=True)
    return list(zip(prepared, judgments, strict=True))


def _configs(profiles):
    if profiles is None:
        # One variable at a time; unrelated retrieval channels are unchanged.
        profiles = [{"fusion": "linear"}] + [
            {"weights": {name: value}} for name, pair in (
                ("lexical", (.01, .12)), ("clues", (.16, .65)),
                ("time", (.06, .36)), ("links", (.1, .5)),
            ) for value in pair
        ]
    result = [{}]
    for value in profiles:
        if not isinstance(value, Mapping) or value.keys() - {"weights", "fusion"}:
            raise ValueError("ranking profiles can set only weights and fusion")
        item = dict(value)
        if "weights" in item:
            if not isinstance(item["weights"], Mapping):
                raise ValueError("weights must be a mapping")
            item["weights"] = dict(item["weights"])
        if item not in result:
            result.append(item)
    return result


def _evaluate(db, examples, version, profile, k):
    ndcg, reciprocal, recalls, first = [], [], [], 0
    for q, labels in examples:
        result = db.search(**q, **profile, mode="exact", limit=k, include_text=False, explain=False)
        if result["stats"]["version"] != version:
            raise MemoryDBError("database changed during ranking calibration")
        grades = [labels.get(row["id"], 0) for row in result["hits"]]
        ideal = sorted(labels.values(), reverse=True)[:k]

        def dcg(values):
            return fsum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(values))

        ndcg.append(dcg(grades) / dcg(ideal))
        reciprocal.append(next((1 / rank for rank, grade in enumerate(grades, 1) if grade), 0))
        recalls.append(sum(g > 0 for g in grades) / len(labels))
        first += int(bool(grades and grades[0]))
    n = len(examples)
    return {"queries": n, "top1": first / n, "mrr_at_k": fsum(reciprocal) / n,
            "recall_at_k": fsum(recalls) / n, "ndcg_at_k": fsum(ndcg) / n}


def fit_ranking(db: MemoryDB, examples: Iterable[Mapping], *, k: int = 10,
                profiles: Iterable[Mapping] | None = None,
                validation: Iterable[Mapping] | None = None) -> dict:
    """Choose fusion settings by mean graded nDCG@k, with optional independent validation.

    Each example is {"query": {...}, "relevant": ["id"]} or supplies positive
    grades as {"id": 3, "another": 1}. The default policy is always compared.
    Ties prefer higher first-hit rates, then reciprocal rank and recall. Exact
    scoring can be expensive. No profiles or judgments are written to the DB.
    Validation is reported separately and never used for profile selection.
    """
    if not isinstance(db, MemoryDB):
        raise TypeError("fit_ranking requires one MemoryDB")
    if type(k) is not int or not 1 <= k <= 10_000:
        raise ValueError("k must be an integer between 1 and 10000")
    configs = _configs(profiles)
    version = db.stats()["version"]
    seen = set()
    train = _prepare_examples(db, examples, seen)
    profiles_report = [{"settings": p, **_evaluate(db, train, version, p, k)} for p in configs]
    best = max(profiles_report, key=lambda p: (p["ndcg_at_k"], p["top1"], p["mrr_at_k"], p["recall_at_k"]))
    chosen = best["settings"]
    report = {"version": version, "k": k, "profiles": profiles_report, "recommended": dict(chosen)}
    if validation is not None:
        holdout = _prepare_examples(db, validation, seen)
        base = _evaluate(db, holdout, version, {}, k)
        test = _evaluate(db, holdout, version, chosen, k) if chosen else base.copy()
        report["validation"] = {"default": base, "recommended": test,
                                "ndcg_delta": test["ndcg_at_k"] - base["ndcg_at_k"]}
    if db.stats()["version"] != version:
        raise MemoryDBError("database changed during ranking calibration")
    return report
