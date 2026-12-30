"""A UTF-8 streaming importer and query client for a local MemoryDB."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path
import sys

from .client import MemoryDB
from .encoder import Encoder


def _parser():
    parser = argparse.ArgumentParser(prog="python -m memorybatter", description=__doc__,
                                     epilog="For multimedia search run python -m memorybatter media --help")
    parser.add_argument("--db", type=Path, required=True, help="dedicated database directory")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--dim", type=int, help="size of precomputed vectors, default 0")
    kind.add_argument("--semantic", action="store_true", help="use the prepared local Chinese BGE model")
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--flat", dest="graph", action="store_const", const="flat",
                       help="score all vectors without a neighbor graph")
    graph.add_argument("--sq4", dest="graph", action="store_const", const="sq4",
                       help="4-bit screening with full-precision reranking on AVX2")
    commands = parser.add_subparsers(dest="command", required=True)
    load = commands.add_parser("ingest", help="upsert one record per JSONL line, committing by batch")
    load.add_argument("source", help="UTF-8 JSONL file, or - for stdin")
    load.add_argument("--batch-size", type=int, default=1024)
    load.add_argument("--checkpoint", action="store_true")
    find = commands.add_parser("search", help="return one JSON result")
    find.add_argument("text", nargs="?", default=None)
    find.add_argument("--options", type=Path, help="UTF-8 file containing a query JSON object")
    find.add_argument("--limit", type=int)
    find.add_argument("--mode", choices=["auto", "fast", "exact"])
    find.add_argument("--clue", action="append", help="soft clue, repeatable")
    find.add_argument("--require-clue", action="append", help="required clue, repeatable")
    find.add_argument("--tag", action="append", help="required tag, repeatable")
    find.add_argument("--from", dest="start", type=int, help="inclusive Unix seconds")
    find.add_argument("--until", type=int, help="exclusive Unix seconds")
    get = commands.add_parser("get", help="read one record with its normalized vector")
    get.add_argument("id")
    commands.add_parser("stats", help="describe the opened index")
    return parser


def _records(stream):
    for number, line in enumerate(stream, 1):
        raw = line.lstrip("\ufeff") if number == 1 else line
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"invalid JSONL at line {number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"expected a memory object at line {number}")
        yield row


def _query(args):
    options = json.loads(args.options.read_text(encoding="utf-8-sig")) if args.options else {}
    if not isinstance(options, dict) or not isinstance(options.get("filter", {}), dict):
        raise ValueError("options must be a query object with an optional filter object")
    for key, value in (("text", args.text), ("clues", args.clue), ("limit", args.limit), ("mode", args.mode)):
        if value is not None:
            options[key] = value
    for key, value in (("all_clues", args.require_clue), ("all_tags", args.tag),
                       ("from", args.start), ("until", args.until)):
        if value is not None:
            options.setdefault("filter", {})[key] = value
    return options


def run(args, progress):
    root = args.db.expanduser()
    if args.command != "ingest" and not (root / "memory.wal").is_file():
        raise FileNotFoundError(f"database does not exist: {root}")
    if args.command == "ingest":
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        if args.source != "-" and not Path(args.source).expanduser().is_file():
            raise FileNotFoundError(args.source)
    model = Encoder() if args.semantic and args.command in ("ingest", "search") else None
    dim = Encoder.dimension if args.semantic else args.dim
    with MemoryDB(root, dimension=dim, encoder=model, graph=args.graph) as db:
        if args.command == "search":
            return db.search(**_query(args))
        if args.command == "stats":
            return db.stats()
        if args.command == "get":
            return db.get(args.id)
        source = (nullcontext(sys.stdin) if args.source == "-" else
                  Path(args.source).expanduser().open(encoding="utf-8-sig"))
        with source as stream:
            records = _records(stream)
            while batch := list(islice(records, args.batch_size)):
                db.apply(upsert=batch)
                progress["records"] += len(batch)
                progress["batches"] += 1
        if args.checkpoint:
            db.checkpoint()
        stats = db.stats()
        return dict(progress, version=stats["version"], live=stats["live"])


def main(argv=None):
    actual = sys.argv[1:] if argv is None else argv
    if actual[:1] == ["media"]:
        from .media import main as media_main
        return media_main(actual[1:])
    args = _parser().parse_args(argv)
    progress = {"records": 0, "batches": 0}
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        result = run(args, progress)
    except (ValueError, OSError, RuntimeError, TypeError, OverflowError, ImportError) as exc:
        error = {"ok": False, "error": str(exc)}
        if args.command == "ingest":
            error["committed"] = progress
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
