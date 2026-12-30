"""Index or search local images, documents, video frames and timed transcripts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ._extract import KINDS
from ._media_store import read_settings
from .encoder import Encoder
from .library import MediaDB
from .speech import WhisperTranscriber
from .vision import VisionEncoder


def _parser():
    parser = argparse.ArgumentParser(prog="python -m memorybatter.media", description=__doc__)
    parser.add_argument("--db", type=Path, help="directory for a dedicated media database")
    parser.add_argument("--graph", choices=("hnsw", "sq4", "flat"),
                        help="override the vector index strategy for this process")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("formats", help="list supported extensions and file kinds")
    load = commands.add_parser("ingest", help="import one file or scan a directory recursively")
    load.add_argument("source", type=Path)
    load.add_argument("--vision", choices=("pixels", "clip", "none"), help="visual space for new databases")
    load.add_argument("--semantic", action="store_true", help="enable Chinese BGE document search")
    load.add_argument("--ocr", action="store_true", help="recognize words in images, scans and video")
    load.add_argument("--speech", choices=("tiny", "base"), help="use a prepared local Whisper model")
    load.add_argument("--language", default="zh", help="speech language, auto for detection")
    subtitles = load.add_mutually_exclusive_group()
    subtitles.add_argument("--subtitles", type=Path, help="SRT or WebVTT for a single audio or video file")
    subtitles.add_argument("--subtitle-track", type=int, help="embedded text track in one video, zero-based")
    load.add_argument("--align-captions", action="store_true",
                      help="also index active subtitles or transcript text on sampled video frames")
    load.add_argument("--every-ms", default=2000, type=int, help="minimum regular frame interval")
    load.add_argument("--max-frames", default=4096, type=int)
    cuts = load.add_mutually_exclusive_group()
    cuts.add_argument("--scene-threshold", type=float, default=0.24)
    cuts.add_argument("--no-scenes", action="store_true")
    load.add_argument("--clue", action="append", default=[])
    load.add_argument("--tag", action="append", default=[])
    load.add_argument("--attr", action="append", default=[], metavar="KEY=VALUE")
    load.add_argument("--source-id", help="stable application ID for a single file")
    load.add_argument("--timestamp", type=int, help="event time in Unix seconds, defaults to mtime")
    load.add_argument("--encoding", help="override automatic text decoding")
    load.add_argument("--ext", action="append", help="directory extension filter, repeatable")
    load.add_argument("--no-recursive", action="store_true")
    load.add_argument("--force", action="store_true", help="rebuild even when unchanged")
    load.add_argument("--checkpoint", action="store_true")
    find = commands.add_parser("search", help="retrieve content, evidence and source positions")
    find.add_argument("text", nargs="?", default=None)
    find.add_argument("--image", type=Path)
    find.add_argument("--channel", choices=("auto", "visual", "text"))
    find.add_argument("--kind", choices=sorted(set(KINDS.values())))
    find.add_argument("--ext", dest="extension")
    find.add_argument("--source-id")
    find.add_argument("--from", dest="from_time", type=int, help="inclusive file event time in Unix seconds")
    find.add_argument("--until", type=int, help="exclusive file event time in Unix seconds")
    find.add_argument("--start-ms", type=int, help="inclusive frame or cue offset in milliseconds")
    find.add_argument("--until-ms", type=int, help="exclusive frame or cue offset in milliseconds")
    find.add_argument("--clue", action="append", help="soft clue, repeatable")
    find.add_argument("--require-clue", action="append", help="required clue, repeatable")
    find.add_argument("--tag", action="append", help="required tag, repeatable")
    find.add_argument("--contains", action="append", help="case-sensitive literal substring")
    find.add_argument("--attr", action="append", metavar="KEY=VALUE")
    find.add_argument("--group", dest="group_by_source", action="store_true", default=None)
    find.add_argument("--limit", type=int)
    find.add_argument("--offset", type=int)
    find.add_argument("--mode", choices=("auto", "fast", "exact"))
    find.add_argument("--ef", type=int, help="vector search breadth or SQ4 shortlist size")
    find.add_argument("--min-score", type=float)
    find.add_argument("--options", type=Path, help="extra MediaDB.search options as local JSON")
    find.add_argument("--html", type=Path, help="create a new private local results page with previews")
    sources = commands.add_parser("sources", help="list indexed source manifests")
    sources.add_argument("--limit", type=int, default=100)
    sources.add_argument("--offset", type=int, default=0)
    delete = commands.add_parser("delete", help="remove a source from the library without changing the original")
    delete.add_argument("source_id")
    for command in ("stats", "checkpoint", "compact"):
        commands.add_parser(command)
    return parser


def _fields(items):
    fields = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not key or not separator or key in fields:
            raise ValueError("Attributes must be distinct KEY=VALUE pairs")
        fields[key] = value
    return fields


def _search_options(args):
    options = json.loads(args.options.read_text("utf-8-sig")) if args.options else {}
    if not isinstance(options, dict) or not isinstance(options.get("filter", {}), dict):
        raise ValueError("Expected a JSON query object")
    for name in ("image", "text", "channel", "kind", "extension", "source_id", "start_ms",
                 "until_ms", "group_by_source", "limit", "offset", "mode", "ef", "min_score"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    if args.clue is not None:
        options["clues"] = args.clue
    for name, value in (("all_clues", args.require_clue), ("all_tags", args.tag), ("from", args.from_time),
                        ("until", args.until), ("contains", args.contains)):
        if value is not None:
            options.setdefault("filter", {})[name] = value
    if args.attr:
        options.setdefault("filter", {}).setdefault("attrs", {}).update(_fields(args.attr))
    return options


def _open(args):
    if not args.db:
        raise ValueError("Pass --db DIRECTORY before the command")
    existing = read_settings(args.db)
    if args.command != "ingest" and not existing:
        raise FileNotFoundError(f"Media database does not exist: {args.db}")
    semantic = getattr(args, "semantic", False) or bool(existing and existing["text"])
    mode = getattr(args, "vision", None)
    if mode is None:
        if existing and existing["visual"] is None:
            mode = "none"
        elif existing and existing["visual"][0].startswith(VisionEncoder.model_id + "+"):
            mode = "clip"
        else:
            mode = "pixels"
    kwargs = {"encoder": Encoder() if semantic else None,
              "vision": {"pixels": "pixels", "none": None, "clip": True}[mode]}
    if args.command == "ingest":
        kwargs["ocr"] = args.ocr
        if args.speech:
            language = None if args.language == "auto" else args.language
            kwargs["transcriber"] = WhisperTranscriber(args.speech, language=language)
    return MediaDB(args.db, graph=args.graph, **kwargs)


def run(args):
    if args.command == "formats":
        return MediaDB.formats()
    if args.command == "ingest":
        args.source = args.source.expanduser().resolve(strict=True)
        if args.source.is_dir() and any(v is not None for v in (args.subtitles, args.subtitle_track, args.source_id)):
            raise ValueError("Use --source-id, --subtitles and --subtitle-track only for individual files")
        if args.source.is_file() and args.ext:
            raise ValueError("--ext is a directory scan option")
    with _open(args) as db:
        if args.command == "ingest":
            options = dict(every_ms=args.every_ms, max_frames=args.max_frames, encoding=args.encoding,
                           scene_threshold=None if args.no_scenes else args.scene_threshold, force=args.force,
                           align_captions=args.align_captions,
                           timestamp=args.timestamp, clues=args.clue, tags=args.tag, attrs=_fields(args.attr))
            if args.source.is_dir():
                result = db.index_directory(args.source, recursive=not args.no_recursive,
                                            extensions=args.ext, **options)
            else:
                result = db.index_file(args.source, source_id=args.source_id, subtitles=args.subtitles,
                                       subtitle_track=args.subtitle_track, **options)
            if args.checkpoint:
                db.checkpoint()
            return result
        if args.command == "search":
            options = _search_options(args)
            result = db.search(**options)
            if args.html is not None:
                db.write_html(result, args.html, title=options.get("text") or "图片与文件检索")
            return result
        if args.command == "sources":
            return db.sources(limit=args.limit, offset=args.offset)
        if args.command == "delete":
            return {"removed": db.delete(args.source_id)}
        if args.command == "checkpoint":
            db.checkpoint()
        if args.command == "compact":
            db.compact()
        return db.stats()


def main(argv=None):
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        result = run(args)
        if args.command == "ingest" and result.get("failed"):
            print(json.dumps({"ok": False, "error": "Some files failed", "result": result},
                             ensure_ascii=False), file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error), "type": type(error).__name__},
                         ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
