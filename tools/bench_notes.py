# SPDX-License-Identifier: GPL-3.0-only
"""Compare durable single-note and grouped ingestion with the same independent records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import MediaDB, VisionEncoder  # noqa: E402


def records(n):
    entries = ("早餐时喝了一杯咖啡。", "门口蹲着一只小猫。", "返程要乘清晨的火车。",
               "观测台记录了火箭的升空过程。", "海边的岩石上有贝壳。")
    return [dict(source_id=f"note-{i}", text=f"第{i}次记录，{entries[i % len(entries)]}",
                 title=f"日志 {i}", timestamp=1700000000 + i, clues=[f"项目{i%11}"],
                 tags=[f"小组{i%7}"], attrs={"owner": str(i % 5)}) for i in range(n)]


def measure(folder, model, rows, group):
    with MediaDB(folder, vision=model) as db:
        start = perf_counter()
        for i in range(0, len(rows), group):
            if group == 1:
                db.index_note(**rows[i])
            else:
                result = db.index_notes(rows[i:i+group])
                assert result["indexed"] == len(rows[i:i+group])
        seconds = perf_counter() - start
    with MediaDB(folder, vision=model) as db:
        state = db.stats()
        assert state["notes"] == len(rows) == state["parts"] and not state["files"]
        if model:
            assert state["cross"]["live"] == len(rows)
        for row in rows:
            assert db.read_note(row["source_id"]) == row["text"]
        sample = db.search(kind="note", filter={"all_clues": ["项目0"], "attrs": {"owner": "0"}})
        assert all(hit["timestamp"] == 1700000000 + int(hit["source"]["id"][5:])
                   and "项目0" in hit["clues"] and hit["attrs"]["owner"] == "0" for hit in sample["hits"])
        assert sample["hits"]
    return dict(group=group, seconds=round(seconds, 4), notes_per_second=round(len(rows) / seconds, 1),
                reopened_verified=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--passage-batch-size", type=int, default=1, help="CLIP passage inference group size")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 2 <= args.group <= 1024 or not 2 <= args.count <= 100000:
        parser.error("Use 2..1024 notes per group and 2..100000 total notes")
    scratch = ROOT / ".bench"
    scratch.mkdir(exist_ok=True)
    model = VisionEncoder(passage_batch_size=args.passage_batch_size) if args.clip else None
    if model:
        list(model.encode_passages(["城市见闻"] * model.passage_batch_size))
    rows = records(args.count)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        data = dict(count=args.count, vision=model.model_id if model else None,
                    passage_batch_size=model.passage_batch_size if model else None,
                    single=measure(Path(tmp) / "single", model, rows, 1),
                    grouped=measure(Path(tmp) / "bulk", model, rows, args.group))
    output = json.dumps(data, indent=2) + "\n"
    print(output, end="")
    if args.output:
        args.output.write_text(output, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
