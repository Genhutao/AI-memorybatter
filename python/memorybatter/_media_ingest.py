"""Streaming adapters from documents, pixels and time-coded media to native rows."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
from time import perf_counter_ns

from ._extract import AUDIO, CAPTIONS, KINDS, MAX_PARTS, VIDEO, chunks, extract
from ._media_store import MediaStore, _json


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


class MediaIngest(MediaStore):
    @staticmethod
    def file_id(path):
        location = os.path.normcase(str(Path(path).expanduser().resolve()))
        return "file-" + sha256(location.encode("utf-8")).hexdigest()

    def _segments(self, path, options, chunk_size, overlap):
        for segment in extract(path, **options):
            # Native PDF text is normally more accurate than OCR. For scan-only
            # pages and pixel sources recognize at full resolution before resizing.
            if segment.image is not None and self.ocr is not None and not segment.text.strip():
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
        total = 0
        while parts := list(islice(stream, batch_size)):
            if total + len(parts) > MAX_PARTS:
                raise ValueError(f"Source exceeds {MAX_PARTS} segments")
            texts, visuals, content, indexes, pictures, positions = [], [], [], [], [], []
            for i, segment in enumerate(parts):
                attrs = {**metadata, **{"mb." + k: str(v) for k, v in segment.location.items()},
                         "mb.origin": segment.origin, "mb.part": str(total + i)}
                text = source["name"]
                if segment.text.strip():
                    text += "\n" + segment.text
                    if self.encoder is not None:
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
            total += len(texts)
            yield texts, visuals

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
        if not isinstance(source_id, str) or not source_id.strip() or "\0" in source_id:
            raise ValueError("source_id must be a nonempty string")
        if any(type(n) is not int or n < 1 for n in (every_ms, max_frames, batch_size, chunk_size)):
            raise ValueError("every_ms, max_frames, batch_size and chunk_size must be positive integers")
        if (type(overlap) is not int or not 0 <= overlap < chunk_size or chunk_size > 16_384
                or batch_size > 1024):
            raise ValueError("Require 0 <= overlap < chunk_size <= 16384 and batch_size <= 1024")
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
        if timestamp is not None and type(timestamp) is not int:
            raise ValueError("timestamp must be integer Unix seconds")
        attrs = dict(attrs) if attrs is not None else {}
        if any(not isinstance(k, str) or not isinstance(v, str) or k.startswith("mb.") for k, v in attrs.items()):
            raise ValueError("Use string attributes outside the reserved mb. namespace")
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
            signature = sha256(_json([manifest, common, attrs, settings]).encode("utf-8")).hexdigest()
            prior = self._manifest(source_id)
            if not force and prior and prior["signature"] == signature:
                if any(_identity(p) != item for p, item in initial.items()):
                    raise ValueError("Source changed during hashing, retry")
                return dict(prior, unchanged=True, elapsed_us=(perf_counter_ns() - started) / 1000)
            manifest["signature"] = signature
            metadata = {**attrs, "mb.source": source_id, "mb.name": path.name, "mb.kind": KINDS[ext],
                        "mb.extension": ext, "mb.bytes": str(size)}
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
