"""Streaming adapters from documents, pixels and time-coded media to native rows."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
from time import perf_counter_ns, time

from ._cross import content_text
from ._extract import AUDIO, CAPTIONS, KINDS, MAX_PARTS, MAX_TEXT_BYTES, VIDEO, Segment, chunks, extract, pdf_needs_ocr
from ._media_store import MediaStore, _json
from .client import MemoryDBError


def _hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _identity(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino


def _model_id(component):
    if component is None:
        return None
    return str(getattr(component, "model_id", type(component).__qualname__))


def _labels(values, name):
    if isinstance(values, str):
        raise TypeError(f"{name} must be a list of strings")
    values = list(values)
    if any(not isinstance(item, str) for item in values):
        raise TypeError(f"Invalid {name}")
    return values


def _validate_source(source_id, timestamp, chunk_size, overlap, batch_size, attrs):
    if not isinstance(source_id, str) or not source_id.strip() or "\0" in source_id:
        raise ValueError("source_id must be a nonempty string")
    if timestamp is not None and type(timestamp) is not int:
        raise ValueError("timestamp must be integer Unix seconds")
    if (type(chunk_size) is not int or type(overlap) is not int or type(batch_size) is not int
            or not 0 <= overlap < chunk_size <= 16_384 or not 1 <= batch_size <= 1024):
        raise ValueError("Require 0 <= overlap < chunk_size <= 16384 and 1 <= batch_size <= 1024")
    attrs = dict(attrs) if attrs is not None else {}
    if any(not isinstance(k, str) or not isinstance(v, str) or k.startswith("mb.") for k, v in attrs.items()):
        raise ValueError("Use string attributes outside the reserved mb. namespace")
    return attrs


def _metadata(source, attrs):
    return {**attrs, **{"mb." + k: str(source[k]) for k in ("name", "kind", "extension", "bytes")},
            "mb.source": source["id"]}


class MediaIngest(MediaStore):
    @staticmethod
    def file_id(path):
        location = os.path.normcase(str(Path(path).expanduser().resolve()))
        return "file-" + sha256(location.encode("utf-8")).hexdigest()

    def _segments(self, path, options, chunk_size, overlap):
        for segment in extract(path, **options):
            # Native PDF text is normally more accurate than OCR. For scan-only
            # pages and pixel sources recognize at full resolution before resizing.
            if (segment.image is not None and self.ocr is not None
                    and (not segment.text.strip() or (segment.origin == "pdf" and pdf_needs_ocr(segment.text)))):
                text = self.ocr.recognize(segment.image).strip()
                if text:
                    segment = replace(segment, text=text, origin="ocr")
            if segment.caption:
                segment = replace(segment, text="\n".join(s for s in (segment.caption, segment.text) if s),
                                  caption="")
            if segment.image is not None:
                if self.appearance:
                    segment = replace(segment, image=self.appearance.prepare(segment.image))
                else:
                    segment = replace(segment, image=None)
            yield from chunks(segment, chunk_size, overlap)

    def _batches(self, source, stream, common, metadata, batch_size):
        records = ((source, n, part, common, metadata) for n, part in enumerate(stream))
        yield from self._batch_records(records, batch_size)

    def _batch_records(self, stream, batch_size):
        while parts := list(islice(stream, batch_size)):
            texts, visuals, content, indexes, pictures, positions = [], [], [], [], [], []
            for i, (source, part, segment, common, metadata) in enumerate(parts):
                if part >= MAX_PARTS:
                    raise ValueError(f"Source exceeds {MAX_PARTS} segments")
                attrs = {**metadata, **{"mb." + k: str(v) for k, v in segment.location.items()},
                         "mb.origin": segment.origin, "mb.part": str(part)}
                text = source["name"]
                # Inline notes have no backing file. Keep even a whitespace-only
                # middle chunk so read_note can reconstruct the exact input.
                content_present = bool(segment.text.strip())
                if content_present or source["kind"] == "note":
                    text += "\n" + segment.text
                    if content_present and self.encoder is not None:
                        content.append(segment.text)
                        indexes.append(i)
                if segment.image is not None:
                    pictures.append(segment.image)
                    positions.append(i)
                texts.append(dict(common, text=text, attrs=attrs))
            if content:
                rows = self.encoder.encode(content, query=False)
                for idx, value in zip(indexes, rows, strict=True):
                    texts[idx]["vector"] = value
            if pictures:
                for idx, (vector, color) in zip(positions, self.appearance.images(pictures), strict=True):
                    texts[idx]["attrs"]["mb.color"] = color
                    visuals.append((idx, dict(texts[idx], vector=vector)))
            yield texts, visuals

    def index_note(self, text, *, source_id, title=None, clues=(), tags=(), attrs=None, timestamp=None,
                   importance=0.0, chunk_size=640, overlap=48, batch_size=32, force=False):
        """Store an inline memory. Replacing a note keeps its event time unless explicitly changed."""
        record = dict(text=text, source_id=source_id, title=title, timestamp=timestamp,
                      attrs=attrs, clues=clues, tags=tags, importance=importance)
        result = self.index_notes([record], batch_size=batch_size, chunk_size=chunk_size,
                                  overlap=overlap, force=force)
        return dict(result["sources"][0], elapsed_us=result["elapsed_us"])

    def _prepare_note(self, *, text, source_id, title=None, clues=(), tags=(), attrs=None, timestamp=None,
                      importance=0.0, chunk_size, overlap, batch_size, force):
        attrs = _validate_source(source_id, timestamp, chunk_size, overlap, batch_size, attrs)
        if not isinstance(text, str) or not text.strip() or "\0" in text:
            raise ValueError("A note requires nonempty text without NUL")
        encoded = text.encode("utf8")
        if len(encoded) > MAX_TEXT_BYTES:
            raise ValueError("Note exceeds 64 MiB")
        title = source_id if title is None else title
        if not isinstance(title, str) or not title.strip() or any(c in title for c in "\r\n\0"):
            raise ValueError("A note requires a nonempty single-line title")
        labels, categories = _labels(clues, "clues"), _labels(tags, "tags")
        prior = self._manifest(source_id)
        if prior and prior["kind"] != "note":
            raise ValueError("Files and inline notes cannot replace each other. Choose a different source_id")
        if timestamp is None:
            timestamp = prior["timestamp"] if prior else int(time())
        source = dict(id=source_id, name=title, path=None, kind="note", extension="",
                      timestamp=timestamp, bytes=len(encoded), sha256=sha256(encoded).hexdigest())
        common = dict(timestamp=timestamp, clues=labels, tags=categories, importance=importance)
        signature = sha256(_json([source, common, attrs, chunk_size, overlap]).encode("utf8")).hexdigest()
        if not force and prior and prior["signature"] == signature:
            return prior, None
        source["signature"] = signature
        segment = Segment(text, {"type": "lines", "line": 1, "last_line": text.rstrip("\n").count("\n") + 1},
                          origin="note")
        # Count overlaps up front to journal the exact recovery bounds for all
        # notes together. Stream long bodies again during bounded encoding.
        count = (1 if len(text) <= chunk_size else
                 sum(1 for _ in islice(chunks(segment, chunk_size, overlap), MAX_PARTS + 1)))
        if count > MAX_PARTS:
            raise ValueError(f"Source exceeds {MAX_PARTS} segments")
        source.update(parts=count, images=0, without_content_text=0)
        return source, (segment, common, _metadata(source, attrs))

    def index_notes(self, records, *, chunk_size=640, overlap=48, batch_size=128, force=False):
        """Atomically upsert up to 1,024 independent notes with a combined 64 MiB text limit."""
        started = perf_counter_ns()
        with self._access():
            manifests, pending, order = {}, {}, []
            size = 0
            for record in records:
                if len(order) >= 1024:
                    raise ValueError("A group can contain at most 1024 notes")
                source, prepared = self._prepare_note(**record, chunk_size=chunk_size, overlap=overlap,
                                                      batch_size=batch_size, force=force)
                key = source["id"]
                if key in manifests:
                    raise ValueError("A source_id can appear only once in a group")
                size += source["bytes"]
                if size > MAX_TEXT_BYTES:
                    raise ValueError("Combined note text exceeds 64 MiB, split into smaller groups")
                order.append(dict(source, unchanged=prepared is None))
                manifests[key] = source
                if prepared is not None:
                    pending[key] = prepared

            def pieces():
                for key, (segment, common, metadata) in pending.items():
                    for n, piece in enumerate(chunks(segment, chunk_size, overlap)):
                        yield manifests[key], n, piece, common, metadata

            if pending:
                changed = {key: manifests[key] for key in pending}
                self._publish_notes(changed, self._batch_records(pieces(), batch_size))
            return dict(indexed=len(pending), unchanged=len(order) - len(pending), sources=order,
                        elapsed_us=(perf_counter_ns() - started) / 1000)

    def read_note(self, source_id):
        """Reassemble original note text without duplicated overlaps. Return None if absent."""
        with self._access():
            source = self._manifest(source_id)
            if source is None:
                return None
            if source["kind"] != "note":
                raise ValueError("read_note requires an inline note ID")
            generation, = self._catalog.execute("SELECT generation FROM sources WHERE id=?", (source_id,)).fetchone()
            parts = []
            end = 0
            for i in range(source["parts"]):
                row = self._text.get(f"{generation}:{i}")
                if row is None:
                    raise MemoryDBError("Note fragment is missing")
                fragment = content_text(row)
                start = int(row["attrs"].get("mb.char_start", 0))
                if not start <= end < start + len(fragment):
                    raise MemoryDBError("Inconsistent note fragment offsets")
                parts.append(fragment[end - start:])
                end = start + len(fragment)
            result = "".join(parts)
            if sha256(result.encode("utf8")).hexdigest() != source["sha256"]:
                raise MemoryDBError("Note content does not match its catalog entry")
            return result

    def index_file(self, path, *, source_id=None, clues=(), tags=(), attrs=None, timestamp=None,
                   importance=0.0, every_ms=2000, max_frames=4096, scene_threshold=0.24,
                   subtitles=None, subtitle_track=None, align_captions=False, chunk_size=640, overlap=48, batch_size=32,
                   encoding=None, force=False):
        """Atomically replace the indexed generation of a local file.

        File mtime is the default event timestamp (Unix seconds). Frame and
        subtitle offsets are stored separately in milliseconds.
        """
        started = perf_counter_ns()
        path = Path(path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("Expected a local regular file")
        if self.path and path.is_relative_to(self.path):
            raise ValueError("Media database files cannot be indexed as content")
        ext = path.suffix.lower().lstrip(".")
        if ext not in KINDS:
            raise ValueError(f"Unsupported extension: {path.suffix}")
        source_id = self.file_id(path) if source_id is None else source_id
        attrs = _validate_source(source_id, timestamp, chunk_size, overlap, batch_size, attrs)
        if any(type(n) is not int or n < 1 for n in (every_ms, max_frames)):
            raise ValueError("every_ms and max_frames must be positive integers")
        if scene_threshold is not None and not 0 < scene_threshold <= 1:
            raise ValueError("scene_threshold must be in (0, 1] or None")
        if type(align_captions) is not bool:
            raise ValueError("align_captions must be a boolean")
        if subtitle_track is not None and (type(subtitle_track) is not int or subtitle_track < 0 or
                                           ext not in VIDEO or subtitles is not None):
            raise ValueError("Use one nonnegative subtitle_track with a video and no sidecar")
        if subtitles is not None:
            subtitles = Path(subtitles).expanduser().resolve(strict=True)
            if (ext not in AUDIO | VIDEO or not subtitles.is_file()
                    or subtitles.suffix.lower().lstrip(".") not in CAPTIONS):
                raise ValueError("Use a local .srt or .vtt transcript with audio or video")
        labels, categories = _labels(clues, "clues"), _labels(tags, "tags")
        with self._access():
            initial = {p: _identity(p) for p in (path, subtitles) if p is not None}
            size, mtime_ns, *_ = initial[path]
            event = timestamp if timestamp is not None else mtime_ns // 1_000_000_000
            manifest = {"id": source_id, "path": str(path), "name": path.name, "kind": KINDS[ext],
                        "extension": ext, "bytes": size, "sha256": _hash_file(path), "timestamp": event}
            if subtitles is not None:
                manifest.update(subtitles=str(subtitles), subtitle_sha256=_hash_file(subtitles))
            if subtitle_track is not None:
                manifest["subtitle_track"] = subtitle_track
            common = dict(timestamp=event, clues=labels, tags=categories, importance=importance)
            settings = dict(encoding=encoding, every_ms=every_ms, max_frames=max_frames,
                            scene_threshold=scene_threshold, chunk_size=chunk_size, overlap=overlap,
                            ocr=_model_id(self.ocr), min_confidence=getattr(self.ocr, "min_confidence", None),
                            speech=_model_id(self.transcriber))
            if align_captions and ext in VIDEO:
                settings["align_captions"] = True
            if ext == "pdf":
                settings["pdf_text"] = "unicode-v2"
            signature = sha256(_json([manifest, common, attrs, settings]).encode("utf-8")).hexdigest()
            prior = self._manifest(source_id)
            if not force and prior and prior["signature"] == signature:
                if any(_identity(p) != item for p, item in initial.items()):
                    raise ValueError("Source changed during hashing, retry")
                return dict(prior, unchanged=True, elapsed_us=(perf_counter_ns() - started) / 1000)
            manifest["signature"] = signature
            metadata = _metadata(manifest, attrs)
            options = dict(pixels=bool(self.appearance or self.ocr), every_ms=every_ms, max_frames=max_frames,
                           scene_threshold=scene_threshold, encoding=encoding, subtitles=subtitles,
                           transcriber=self.transcriber if subtitles is None else None,
                           align_captions=align_captions, subtitle_track=subtitle_track)

            def batches():
                stream = self._segments(path, options, chunk_size, overlap)
                yield from self._batches(manifest, stream, common, metadata, batch_size)
                if any(_identity(p) != item for p, item in initial.items()):
                    raise ValueError("Source changed during extraction, retry")

            result = self._publish(manifest, batches())
            result["elapsed_us"] = (perf_counter_ns() - started) / 1000
            return result

    def index_directory(self, root, *, recursive=True, include_hidden=False, extensions=None,
                        pair_subtitles=True, fail_fast=False, **options):
        """Index supported files without following symlinks or pruning missing originals."""
        if {"source_id", "subtitles", "subtitle_track"} & options.keys():
            raise ValueError("source_id, subtitles and subtitle_track apply to single files only")
        root = Path(root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Expected a directory")
        allowed = set(KINDS)
        if extensions is not None:
            allowed = {v.lower().lstrip(".") for v in _labels(extensions, "extensions")}
            if not allowed <= set(KINDS):
                raise ValueError(f"Unknown file extensions: {sorted(allowed - set(KINDS))}")
        report = {"indexed": 0, "unchanged": 0, "parts": 0, "skipped": 0, "failed": 0, "errors": []}

        def visible(p):
            return (include_hidden or not p.name.startswith(".")) and not p.is_symlink() and not (
                getattr(p, "is_junction", lambda: False)())

        def failure(path, exc):
            if fail_fast:
                raise exc
            report["failed"] += 1
            if len(report["errors"]) < 100:
                report["errors"].append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

        for folder, subdirs, files in os.walk(root, followlinks=False, onerror=lambda e: failure(e.filename, e)):
            parent = Path(folder)
            if ((self.path and parent.is_relative_to(self.path)) or parent.name.endswith(".mbdb")
                    or (parent / "memory.wal").is_file() or (parent / "media.sqlite3").is_file()):
                subdirs.clear()
                continue
            subdirs[:] = sorted(d for d in subdirs if recursive and visible(parent / d))
            candidates = [parent / f for f in sorted(files) if visible(parent / f)]
            selected = [p for p in candidates if p.suffix.lower().lstrip(".") in allowed]
            report["skipped"] += len(files) - len(selected)
            sidecars = {}
            if pair_subtitles:
                # A media extension filter narrows source files. A matching
                # transcript remains an input to that source even if .srt
                # and .vtt were not requested as standalone files.
                captions = {(os.path.normcase(p.stem), p.suffix.lower()): p for p in candidates
                            if p.suffix.lower().lstrip(".") in CAPTIONS}
                for file in selected:
                    if file.suffix.lower().lstrip(".") in VIDEO | AUDIO:
                        stem = os.path.normcase(file.stem)
                        match = captions.get((stem, ".srt")) or captions.get((stem, ".vtt"))
                        if match is not None:
                            sidecars[file] = match
            paired = set(sidecars.values())
            for file in selected:
                if file in paired:
                    continue
                try:
                    result = self.index_file(file, subtitles=sidecars.get(file), **options)
                except Exception as exc:
                    failure(file, exc)
                    continue
                report["unchanged" if result["unchanged"] else "indexed"] += 1
                report["parts"] += result["parts"]
        return report
