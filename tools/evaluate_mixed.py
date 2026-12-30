"""Measure constrained semantic retrieval on an explicitly synthetic replicated bank.

Each labeled Chinese sentence has eight different accounts and four time periods.
Copies share text and vector. The required account, time, and meaning can be
recovered only by considering the three signals together. This is a diagnostic
of query planning and score fusion, not additional independent semantic labels.
"""
from __future__ import annotations

import argparse
import json
import time

from evaluate_semantic import Encoder, MemoryDB, ROOT, metrics, percentiles, rows


def run(accounts: int, epochs: int, rounds: int):
    assert accounts > 1 and epochs > 1 and rounds > 0
    docs = rows(ROOT / "data/semantic_memories.jsonl")
    questions = rows(ROOT / "data/semantic_queries.jsonl")
    encoder = Encoder()
    dv = encoder.encode([d["text"] for d in docs])
    qv = encoder.encode([q["text"] for q in questions], query=True)
    base = 1_700_000_000
    interval = 30 * 86400

    def copies(epoch, account):
        return [{"id": f"{d['id']}/{account}/{epoch}", "text": d["text"], "vector": v,
                 "timestamp": base + epoch*interval + i,
                 "clues": [f"客户{account}", f"主题{i//4}"],
                 "tags": [f"区域{account%2}"], "attrs": {"来源": "模拟档案"}}
                for i, (d, v) in enumerate(zip(docs, dv))]

    with MemoryDB(dimension=encoder.dimension) as db:
        start = time.perf_counter()
        for epoch in range(epochs):
            for account in range(accounts):
                db.apply(upsert=copies(epoch, account))
        report = {"accounts": accounts, "epochs": epochs, "queries": len(questions),
                  "build_s": round(time.perf_counter()-start, 3), "db": db.stats(), "cases": {}}
        for case in ("soft", "hard", "joint"):
            correct, timings, recalls, plans = [], [], [], {}
            for i, (question, vector) in enumerate(zip(questions, qv)):
                account = (i * 13 + 3) % accounts
                epoch = (i * 11 + 1) % epochs
                t = base + epoch*interval
                target = [f"{k}/{account}/{epoch}" for k in question["relevant"]]
                args = {"text": question["text"], "vector": vector, "limit": 5,
                        "filter": {"attrs": {"来源": "模拟档案"}}}
                if case in ("soft", "joint"):
                    args.update(clues=[f"客户{account}"],
                                near={"at": t + len(docs)//2, "half_life": interval/4})
                if case in ("hard", "joint"):
                    args["filter"].update(all_clues=[f"客户{account}"], **{"from": t, "until": t+interval})
                truth = db.search(**args, mode="exact")
                expected = {h["id"] for h in truth["hits"]}
                for _ in range(rounds):
                    result = db.search(**args)
                    timings.append(result["stats"]["elapsed_us"])
                hits = result["hits"]
                if case != "soft":
                    assert all(f"客户{account}" in h["clues"] and t <= h["timestamp"] < t+interval
                               for h in hits), "a hard condition was violated"
                correct.append(next((r for r, h in enumerate(hits, 1) if h["id"] in target), float("inf")))
                recalls.append(len({h["id"] for h in hits} & expected)/len(expected))
                plan = result["stats"]["plan"]
                plans[plan] = plans.get(plan, 0)+1
            report["cases"][case] = {**metrics(correct), "precision_limit": 5,
                "recall_vs_exact_at_5": round(sum(recalls)/len(recalls), 6),
                "native": percentiles(timings), "plans": plans}
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.accounts, args.epochs, args.rounds), indent=2))
