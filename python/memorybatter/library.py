"""Searchable file collections. Document and image embeddings never share an index."""
from __future__ import annotations

from array import array
from hashlib import sha256
from itertools import islice
from time import perf_counter_ns
from unicodedata import normalize

from ._appearance import Appearance
from ._extract import KINDS
from ._media_ingest import MediaIngest
from ._media_store import _json
from .client import MemoryDBError
from .vision import OCR, VisionEncoder

_PIXEL_KINDS = {"pdf", "document", "slides", "table", "image", "video", "ebook"}
_STRINGS = {"origin", "type", "sheet", "member", "color", "caption_origin", "chapter_file"}
_METADATA = {"id", "path", "kind", "extension", "name", "bytes", "sha256"}
_RESERVED = {"source", "name", "kind", "extension", "bytes"}


def _clip(value):
    return max(0.0, min(1.0, value))


def _result_key(queries, params):
    # Fingerprint the actual native f32 inputs after reading any reference
    # image. Neither a file path nor a user-supplied source ID implies identity.
    digest = sha256(_json([list(queries), params]).encode("utf8"))
    for query in queries.values():
        vector = query.get("vector")
        if vector is None:
            digest.update(b"n")
        else:
            if isinstance(vector, (bytes, bytearray, str)):
                return None
            if not isinstance(vector, (list, tuple, array)):
                try:
                    view = memoryview(vector)
                except TypeError:
                    return None
                if view.ndim != 1:
                    return None
            packed = array("f", vector)
            digest.update(b"v" + len(packed).to_bytes(8, "little"))
            digest.update(packed)
    return digest.digest()


def _constraints(filters, source_id, kind, extension, start_ms, until_ms):
    conditions = dict(filters)
    attrs = dict(conditions.get("attrs", {}))
    if kind is not None and kind not in set(KINDS.values()):
        raise ValueError(f"Unknown file kind: {kind}")
    if extension is not None:
        extension = extension.lower().lstrip(".")
        if extension not in KINDS:
            raise ValueError(f"Unsupported extension: {extension}")
    for key, value in (("mb.source", source_id), ("mb.kind", kind), ("mb.extension", extension)):
        if value is None:
            continue
        if key in attrs and attrs[key] != value:
            raise ValueError(f"Conflicting filters for {key}")
        attrs[key] = value
    if attrs:
        conditions["attrs"] = attrs
    if start_ms is not None or until_ms is not None:
        if any(type(v) is not int or v < 0 for v in (start_ms, until_ms) if v is not None):
            raise ValueError("Media offsets must be nonnegative integers in milliseconds")
        ranges = dict(conditions.get("ranges", {}))
        if "mb.start_ms" in ranges:
            raise ValueError("Define the media offset range only once")
        ranges["mb.start_ms"] = {k: v for k, v in (("gte", start_ms), ("lt", until_ms)) if v is not None}
        conditions["ranges"] = ranges
    return conditions


def _decompose(attrs):
    location = {}
    user = {}
    for key, value in attrs.items():
        if not key.startswith("mb."):
            user[key] = value
            continue
        key = key[3:]
        if key in _RESERVED:
            continue
        if key == "scene_cut":
            value = value == "True"
        elif key not in _STRINGS:
            value = int(value)
        location[key] = value
    return user, location


def _strength(name, hit, rank, exact, neural):
    """Heuristic within-channel evidence for short Chinese queries, not probabilities."""
    score, evidence = hit["score"], hit.get("evidence", {})
    similarity = evidence.get("semantic")
    if name == "text":
        if exact:
            return 0.97 + 0.03 * score
        if evidence.get("identifier_coverage") == 1.0:
            return 0.92 + 0.04 * score
        if similarity is None:
            strength = score
        else:
            strength = max(evidence.get("lexical", 0), _clip(1.45 * similarity - 0.25))
    elif similarity is not None:
        strength = _clip(0.45 + 3.8 * (similarity - 0.30)) if neural else _clip(similarity * 1.414214)
    else:
        strength = score
    # Preserve the effect of soft clues and temporal preferences.
    if similarity is not None:
        strength += score - (1 + similarity) * 0.5
    return min(0.96, _clip(strength) * 0.90 + 0.06 / (1 + (rank - 1) / 8))


class MediaDB(MediaIngest):
    """One catalog over independent document and visual indexes.

    By default, image queries use a compact color and layout signature. Set
    vision=VisionEncoder() for semantic Chinese text-to-image retrieval,
    encoder=Encoder() for document semantics, and ocr=True for screenshot text.
    """

    def __init__(self, path=None, *, encoder=None, vision="pixels", ocr=None, transcriber=None, graph=None,
                 cache_bytes=0):
        if vision is True:
            vision = VisionEncoder()
        if vision is False:
            vision = None
        if isinstance(vision, str) and vision != "pixels":
            raise ValueError("Use vision='pixels', None, True or a visual encoder instance")
        self.ocr = OCR() if ocr is True else (None if ocr is False else ocr)
        self.transcriber = transcriber
        appearance = Appearance(vision) if vision is not None else None
        super().__init__(path, encoder, appearance, graph, cache_bytes)

    def clear_result_cache(self):
        """Discard cached result snapshots. Model embedding caches are independent."""
        with self._access():
            self._results.clear()

    @staticmethod
    def formats():
        return dict(sorted(KINDS.items()))

    def image_vector(self, image, *, text=""):
        """Precompute a reusable visual query in this collection's embedding space."""
        if not self.appearance:
            raise ValueError("Visual indexing is disabled")
        return self.appearance.query(text, image)

    def search_vectors(self, vectors, *, limit=10, offset=0, kind=None, extension=None, source_id=None,
                       start_ms=None, until_ms=None, explain=True, include_text=True, **options):
        """Search precomputed visual queries in input order against one generation.

        Each response has the same hit format as search(visual_vector=...). For a
        group of up to 16 vectors, elapsed_us is its measured wall time divided
        by batch_size. The caller is responsible for using the same image model.
        """
        if self.appearance is None:
            raise ValueError("This library has no visual encoder")
        if not isinstance(explain, bool) or not isinstance(include_text, bool):
            raise TypeError("explain and include_text must be booleans")
        if type(limit) is not int or type(offset) is not int or limit < 1 or offset < 0 or limit + offset > 10000:
            raise ValueError("Require limit >= 1, offset >= 0 and limit + offset <= 10000")
        if {"vector", "text", "image", "visual_vector", "channel", "group_by_source", "pool"} & options.keys():
            raise ValueError("Pass precomputed visual vectors and single-channel search options only")
        constraints = _constraints(options.pop("filter", {}), source_id, kind, extension, start_ms, until_ms)
        params = dict(filter=constraints, limit=limit, offset=offset,
                      explain=explain, include_text=include_text, **options)
        stream = iter(vectors)
        answers = []
        with self._access():
            while batch := list(islice(stream, 16)):
                started = perf_counter_ns()
                if any(v is None or isinstance(v, (bytes, str)) for v in batch):
                    raise ValueError("Expected visual vectors")
                results = self._visual.search_many(dict(params, vector=v) for v in batch)
                for result in results:
                    stats = result["stats"]
                    ranked = self._merge({"visual": result}, "", 0, False, explain)
                    hits = [self._decorate(hit, matches, score, explain, include_text)
                            for score, hit, matches in ranked]
                    answers.append({"hits": hits, "stats": {
                        "plan": "visual", "pool": offset + limit, "grouped": False,
                        "candidate_pool_full": len(hits) == limit and stats["live"] > offset + limit,
                        "exhaustive": stats["exhaustive"], "channels": {"visual": stats},
                        "batch_size": len(batch), "encode_us": 0, "engine_us": stats["elapsed_us"],
                    }})
                share = (perf_counter_ns() - started) / 1000 / len(batch)
                for answer in answers[-len(batch):]:
                    answer["stats"]["elapsed_us"] = share
        return answers

    def preview(self, hit, *, max_side=512):
        """Return a Pillow thumbnail for a current visual hit, or None for a text-only location."""
        from ._preview import previews
        with self._access():
            return previews(self, [hit], max_side=max_side).get(hit["id"])

    def write_html(self, result, destination, *, title="图片与文件检索"):
        """Write a new standalone local results page, never overwriting another file."""
        from ._preview import write_results
        with self._access():
            return write_results(self, result, destination, title=title)

    def _decorate(self, hit, matches, score, explain, include_text):
        manifest = self._manifest(hit["attrs"]["mb.source"])
        if not manifest:
            raise MemoryDBError("Unpublished media hit")
        user, address = _decompose(hit["attrs"])
        result = {key: hit[key] for key in ("id", "timestamp", "clues", "tags", "links")}
        result.update(score=score, attrs=user, source={k: v for k, v in manifest.items() if k in _METADATA},
                      location=address)
        if include_text:
            result["text"] = hit.get("text", "").partition("\n")[2]
        if explain:
            result["evidence"] = matches
        return result

    def _merge(self, responses, text, minimum, group, explain):
        fused = len(responses) > 1
        combined = {}
        needle = normalize("NFKC", text).strip().casefold() if text else ""
        for channel, response in responses.items():
            for rank, hit in enumerate(response["hits"], 1):
                key = hit["id"]
                if key not in combined:
                    combined[key] = (hit, {}, [])
                _, matches, values = combined[key]
                exact = bool(channel == "text" and needle and
                             needle in normalize("NFKC", hit.get("text", "")).casefold())
                value = (_strength(channel, hit, rank, exact, bool(self.appearance.model))
                         if fused else hit["score"])
                values.append(value)
                if explain:
                    matches[channel] = {"rank": rank, "score": hit["score"], "strength": value,
                                        "features": hit["evidence"]}
                    if channel == "text":
                        matches[channel]["exact_phrase"] = exact
        scored = []
        for hit, matches, values in combined.values():
            score = max(values)
            if len(values) > 1:
                score += (1.0 - score) * min(values) * 0.35
            if score >= minimum:
                scored.append((score, hit, matches))
        if fused:
            # Stable ties preserve each index's native timeline/row order.
            scored.sort(key=lambda t: (-t[0], -t[1]["timestamp"]))
        if group:
            sources = set()
            distinct = []
            for row in scored:
                key = row[1]["attrs"]["mb.source"]
                if key not in sources:
                    sources.add(key)
                    distinct.append(row)
            scored = distinct
        return scored

    def search(self, text="", *, image=None, visual_vector=None, channel="auto", kind=None,
               extension=None, source_id=None, start_ms=None, until_ms=None, group_by_source=False,
               limit=10, offset=0, min_score=0.0, explain=True, include_text=True, pool=None, **options):
        """Search pixels, text, or both. A supplied reference image uses the visual index."""
        started = perf_counter_ns()
        if channel not in ("auto", "text", "visual"):
            raise ValueError("channel must be auto, text or visual")
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text.encode("utf-8")) > 16384:
            raise ValueError("Text query exceeds 16384 UTF-8 bytes")
        if not all(isinstance(flag, bool) for flag in (group_by_source, explain, include_text)):
            raise TypeError("group_by_source, explain and include_text must be booleans")
        if type(limit) is not int or type(offset) is not int or limit < 1 or offset < 0 or limit + offset > 10000:
            raise ValueError("Require limit >= 1, offset >= 0 and limit + offset <= 10000")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be within [0, 1]")
        need = offset + limit
        if pool is not None and (type(pool) is not int or not need <= pool <= 10000):
            raise ValueError("pool must cover the requested page and be <= 10000")
        if "vector" in options:
            raise ValueError("Use visual_vector for precomputed image queries or MemoryDB for raw vector queries")
        if visual_vector is not None and (image is not None or text.strip()):
            raise ValueError("Pass a visual_vector alone or an image with optional text")
        by_image = image is not None or visual_vector is not None
        if by_image and channel == "text":
            raise ValueError("Image queries require the visual channel")
        constraints = _constraints(options.pop("filter", {}), source_id, kind, extension, start_ms, until_ms)
        options["filter"] = constraints
        with self._access():
            begin = perf_counter_ns()
            queries = {}
            if not by_image and channel != "visual":
                query = {"text": text}
                if self.encoder and text.strip():
                    query["vector"], = self.encoder.encode([text], query=True)
                queries["text"] = query
            inferred = constraints.get("attrs", {}).get("mb.kind")
            if extension:
                inferred = KINDS[extension.lower().lstrip(".")]
            visual = channel == "visual" or by_image
            if visual and self.appearance is None:
                raise ValueError("This library has no visual encoder")
            has_images = bool(self._image_count)
            if source_id is not None and has_images:
                source = self._manifest(source_id)
                has_images = bool(source and source["images"])
            if (self.appearance and (visual or (channel == "auto" and has_images
                    and text.strip() and (inferred is None or inferred in _PIXEL_KINDS)))):
                if visual_vector is None:
                    visual_vector = self.appearance.query(text, image)
                if visual_vector is not None:
                    queries["visual"] = {"vector": visual_vector}
                elif not queries:
                    raise ValueError("Provide an image, a color description or enable Chinese CLIP")
            encoded_us = (perf_counter_ns() - begin) / 1000
            fused = len(queries) > 1
            if fused and options.get("feedback") is not None:
                raise ValueError("Feedback IDs belong to a single channel, specify text or visual")
            cache_key = None
            if self._results.budget and limit <= 100:
                cache_key = _result_key(queries, [text, options, limit, offset, pool, group_by_source,
                                                  min_score, explain, include_text])
                saved = self._results.get(cache_key) if cache_key is not None else None
                if saved is not None:
                    stats = saved["stats"]
                    for counters in stats["channels"].values():
                        counters.update(plan="cache", scored=0, eligible_scored=0, expanded=0,
                                        candidate_budget=0, ef_used=0, elapsed_us=0)
                    stats.update(cache_hit=True, encode_us=encoded_us, engine_us=0,
                                 elapsed_us=(perf_counter_ns() - started) / 1000)
                    return saved
            width = pool or (min(10000, max(24, 3 * need)) if fused or group_by_source else need)
            native_us = 0
            while True:
                responses = {}
                for name, query in queries.items():
                    db = self._text if name == "text" else self._visual
                    response = db.search(**query, limit=width, explain=explain or fused,
                                         include_text=include_text or fused or explain,
                                         min_score=0 if fused else min_score, **options)
                    native_us += response["stats"]["elapsed_us"]
                    responses[name] = response
                ranked = self._merge(responses, text, min_score, group_by_source, explain)
                capped = any(len(r["hits"]) == width and r["stats"]["live"] > width
                             for r in responses.values())
                if not group_by_source or len(ranked) >= need or not capped or width >= 10000 or pool is not None:
                    break
                width = min(10000, width * 2)
            hits = [self._decorate(hit, matches, score, explain, include_text)
                    for score, hit, matches in ranked[offset:need]]
            stats = {"plan": "fusion" if fused else next(iter(queries)), "pool": width,
                     "candidate_pool_full": capped, "grouped": bool(group_by_source),
                     "exhaustive": all(r["stats"]["exhaustive"] for r in responses.values())
                                   and not (capped and (fused or group_by_source)),
                     "channels": {k: v["stats"] for k, v in responses.items()},
                     "encode_us": encoded_us, "engine_us": native_us,
                     "elapsed_us": (perf_counter_ns() - started) / 1000}
            answer = {"hits": hits, "stats": stats}
            if self._results.budget:
                stats["cache_hit"] = False
                if cache_key is not None:
                    self._results.put(cache_key, answer)
                    stats["elapsed_us"] = (perf_counter_ns() - started) / 1000
            return answer
