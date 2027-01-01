"""Local file retrieval with independent document, image and CLIP passage indexes."""
from __future__ import annotations

from array import array
from hashlib import sha256
from itertools import islice
from time import perf_counter_ns
from unicodedata import normalize

from ._appearance import Appearance
from ._associations import expand
from ._cross import compatible, content_text, cross_query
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
    if kind is not None and kind not in {*KINDS.values(), "note"}:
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


def _strength(name, hit, rank, exact, neural, by_image=False, shift=0.0):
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
    elif similarity is not None and by_image and name == "visual":
        # Image/image cosine has a higher baseline than image/text cosine.
        # A near-identical reference should win even against a good caption.
        if similarity > 0.98:
            return _clip(score)
        strength = _clip(1.52 * similarity - 0.46)
    elif similarity is not None:
        adjusted = similarity + shift if name == "cross" else similarity
        strength = _clip(0.45 + 3.8 * (adjusted - 0.30)) if neural else _clip(similarity * 1.414214)
    else:
        strength = score
    # Preserve the effect of soft clues and temporal preferences.
    if similarity is not None:
        strength += score - (1 + similarity) * 0.5
    return min(0.96, _clip(strength) * 0.90 + 0.06 / (1 + (rank - 1) / 8))


class MediaDB(MediaIngest):
    """One catalog over independent document, visual and cross-modal indexes.

    By default, image queries use a compact color and layout signature. Set
    vision=VisionEncoder() for semantic Chinese text-to-image and image-to-text retrieval,
    encoder=Encoder() for document semantics, and ocr=True for screenshot text.
    """

    def __init__(self, path=None, *, encoder=None, vision="pixels", ocr=None, transcriber=None, graph=None,
                 cache_bytes=0, cross_modal=None):
        if vision is True:
            vision = VisionEncoder()
        if vision is False:
            vision = None
        if isinstance(vision, str) and vision != "pixels":
            raise ValueError("Use vision='pixels', None, True or a visual encoder instance")
        self.ocr = OCR() if ocr is True else (None if ocr is False else ocr)
        self.transcriber = transcriber
        appearance = Appearance(vision) if vision is not None else None
        super().__init__(path, encoder, appearance, graph, cache_bytes, cross_modal)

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
                       start_ms=None, until_ms=None, explain=True, include_text=True, channel="auto",
                       min_score=0.0, group_by_source=False, pool=None, calibrate_cross=True, **options):
        """Search up to 16 image vectors per native batch in input order.

        As in search(), auto uses the enabled indexes. The caller supplies
        image_vector() outputs from the same model. Times are per-query shares.
        """
        if self.appearance is None:
            raise ValueError("This library has no visual encoder")
        self._validate(channel, limit, offset, min_score, pool, group_by_source, explain, include_text, calibrate_cross)
        if {"vector", "text", "image", "visual_vector", "associate", "association_window"} & options.keys():
            raise ValueError("Use single search for text, images or association expansion")
        options["filter"] = _constraints(options.get("filter", {}), source_id, kind, extension, start_ms, until_ms)
        stream, answers = iter(vectors), []
        with self._access():
            inferred, has_images = self._scope(options["filter"])
            names = self._image_channels(channel, inferred, has_images)
            while batch := list(islice(stream, 16)):
                started = perf_counter_ns()
                if any(v is None or isinstance(v, (bytes, str)) for v in batch):
                    raise ValueError("Expected visual vectors")
                plans = [self._image_plan(names, v) for v in batch]
                answers.extend(self._execute(plans, options, "", True, limit, offset, min_score, pool,
                                             group_by_source, explain, include_text, calibrate_cross))
                share = (perf_counter_ns() - started) / 1000 / len(batch)
                for answer in answers[-len(batch):]:
                    answer["stats"].update(elapsed_us=share, batch_size=len(batch), encode_us=0)
                    if channel == "auto" and not self._cross and compatible(self.appearance):
                        answer["stats"]["can_upgrade"] = True
        return answers

    def preview(self, hit, *, max_side=512):
        """Return a Pillow thumbnail for a current visual hit, or None for a text-only location."""
        from ._preview import previews
        with self._access():
            return previews(self, [hit], max_side=max_side).get(hit["id"])

    def write_html(self, result, destination, *, title="图片与文件检索", reference=None):
        """Write a new standalone local results page, never overwriting another file."""
        from ._preview import write_results
        with self._access():
            return write_results(self, result, destination, title=title, reference=reference)

    def _decorate(self, hit, matches, score, explain, include_text):
        manifest = self._manifest(hit["attrs"]["mb.source"])
        if not manifest:
            raise MemoryDBError("Unpublished media hit")
        user, address = _decompose(hit["attrs"])
        result = {key: hit[key] for key in ("id", "timestamp", "clues", "tags", "links")}
        result.update(score=score, attrs=user, source={k: v for k, v in manifest.items() if k in _METADATA},
                      location=address)
        if include_text:
            # Only a long cross-modal hit needs a second lookup. Return the
            # original fragment, so saved window offsets are reproducible.
            raw = self._text.get(hit["id"]) if hit.get("_partial") else hit
            result["text"] = content_text(raw)
        if explain:
            result["evidence"] = matches
        return result

    def _merge(self, responses, text, minimum, group, explain, *, by_image=False, associations=None, shift=0.0):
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
                value = (_strength(channel, hit, rank, exact, bool(self.appearance.model), by_image, shift)
                         if fused else hit["score"])
                values.append(value)
                if explain:
                    matches[channel] = {"rank": rank, "score": hit["score"], "strength": value,
                                        "features": hit["evidence"]}
                    if channel == "text":
                        matches[channel]["exact_phrase"] = exact
                    elif channel == "cross":
                        start, end = hit["_span"]
                        matches[channel].update(start=start, end=end)
        direct = {}
        for key, (_, _, values) in combined.items():
            score = max(values)
            if len(values) > 1:
                score += (1.0 - score) * min(values) * 0.35
            direct[key] = score
        for key, (hit, proof) in (associations or {}).items():
            if key not in combined:
                combined[key] = (hit, {}, [])
                # The extra search already measured the candidate's semantic
                # score. Don't reset it to zero just outside the direct pool.
                rank = len(responses["cross"]["hits"]) + 1
                direct[key] = (_strength("cross", hit, rank, False, True, by_image, shift)
                               if fused else hit["score"])
            if explain:
                combined[key][1]["association"] = proof
        scored = []
        for key, (hit, matches, _) in combined.items():
            score = direct.get(key, 0.0)
            if associations and key in associations:
                proof = associations[key][1]
                # Indirect evidence can close part of the gap to its seed.
                # Never let it outrank that seed on the strength of the link.
                # A photo used only for context is deliberately absent from
                # passage-only output. Use its own visual retrieval score.
                if proof["channel"] in responses:
                    proof["seed_score"] = direct[proof["via"]]
                boost = max(0, proof["seed_score"] - score) * proof["strength"]
                if explain:
                    proof["base_score"] = score
                    proof["boost"] = boost
                score += boost
            if score >= minimum:
                scored.append((score, hit, matches))
        if fused or associations:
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

    def _image_channels(self, channel, inferred, has_images):
        if channel == "visual":
            return ["visual"]
        if channel in ("text", "cross"):
            if not self._cross:
                if compatible(self.appearance):
                    raise ValueError("Run db.enable_cross_modal() or the media upgrade command first")
                raise ValueError("Image-to-text search requires vision=VisionEncoder() or --vision clip")
            return ["cross"]
        if not self._cross or not self._cross.count:
            return ["visual"]
        if not has_images or (inferred and inferred not in _PIXEL_KINDS):
            return ["cross"]
        return ["visual", "cross"]

    @staticmethod
    def _validate(channel, limit, offset, min_score, pool, group_by_source, explain, include_text, calibrate_cross):
        if not isinstance(calibrate_cross, bool):
            raise TypeError("calibrate_cross must be a boolean")
        if channel not in ("auto", "text", "visual", "cross"):
            raise ValueError("channel must be auto, text, visual or cross")
        if not all(isinstance(flag, bool) for flag in (group_by_source, explain, include_text)):
            raise TypeError("group_by_source, explain and include_text must be booleans")
        if type(limit) is not int or type(offset) is not int or limit < 1 or offset < 0 or limit + offset > 10000:
            raise ValueError("Require limit >= 1, offset >= 0 and limit + offset <= 10000")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be within [0, 1]")
        need = offset + limit
        if pool is not None and (type(pool) is not int or not need <= pool <= 10000):
            raise ValueError("pool must cover the requested page and be <= 10000")

    def _scope(self, constraints):
        attrs = constraints.get("attrs", {})
        inferred = KINDS.get(attrs.get("mb.extension"), attrs.get("mb.kind"))
        has_images = bool(self._image_count)
        if has_images and "mb.source" in attrs:
            source = self._manifest(attrs["mb.source"])
            has_images = bool(source and source["images"])
        return inferred, has_images

    def _image_plan(self, names, vector):
        return {name: {"vector": cross_query(vector, self.appearance) if name == "cross" else vector}
                for name in names}

    def _execute(self, plans, options, text, by_image, limit, offset, min_score, pool, group,
                 explain, include_text, calibrate_cross, associate=False, window=None):
        """Batch each channel and widen only queries starved by deduplication."""
        names = tuple(k for k in plans[0] if k != "visual_seed")
        fused = len(names) > 1
        if (fused or "cross" in names) and options.get("feedback") is not None:
            raise ValueError("Feedback requires a single visual or document-text channel")
        need = limit + offset
        grouped_cross = (group and names == ("cross",) and pool is None
                         and options.keys() <= {"mode", "filter", "ef", "candidates"})
        overfetch = fused or associate or (group and not grouped_cross)
        width = pool or (min(10000, max(24, 3 * need)) if overfetch else need)
        engines = {"text": self._text, "visual": self._visual}
        shifts = [0.] * len(plans)
        if "cross" in names:
            engines["cross"] = self._cross.native
            cross_filters = self._cross.filters(options["filter"])
            if calibrate_cross:
                for i, plan in enumerate(plans):
                    query = plan["cross"]
                    query["vector"], shifts[i] = self._cross.calibrate(query["vector"])
        pending = list(range(len(plans)))
        answers = [None] * len(plans)
        elapsed = [0] * len(plans)
        visual_seed = None
        if "visual_seed" in plans[0]:
            # Only a single search can request association expansion. Keep
            # the visual lookup out of fusion and perform it once per query.
            visual_seed = self._visual.search(**plans[0]["visual_seed"], **options,
                                              limit=3, explain=True, include_text=False)
            elapsed[0] += visual_seed["stats"]["elapsed_us"]
        while pending:
            responses = {i: {} for i in pending}
            supplements = {}
            capped = set()
            duplicates = set()
            for name in names:
                params = dict(options, limit=width, explain=explain or fused or associate,
                              include_text=include_text or (name == "text" and (explain or fused)),
                              min_score=0 if fused or associate else min_score)
                if name == "cross":
                    params["filter"] = cross_filters
                engine = engines[name]
                if len(pending) == 1:
                    results = [engine.search(**plans[pending[0]][name], **params)]
                else:
                    results = engine.search_many(dict(params, **plans[i][name]) for i in pending)
                for i, response in zip(pending, results, strict=True):
                    stats = response["stats"]
                    elapsed[i] += stats["elapsed_us"]
                    size = len(response["hits"])
                    if size == width and stats["live"] > width:
                        capped.add(i)
                        if grouped_cross:
                            done, extra = self._cross.complete_groups(response, plans[i][name], params, need)
                            if extra is not None:
                                elapsed[i] += extra["elapsed_us"]
                                supplements[i] = extra
                            if done:
                                capped.discard(i)
                    if name == "cross":
                        self._cross.collapse(response)
                        if len(response["hits"]) < size:
                            duplicates.add(i)
                    responses[i][name] = response
            retry = []
            for i in pending:
                rows = responses[i]
                associated, paths = {}, {}
                if associate:
                    seeds = dict(rows, visual=visual_seed) if visual_seed is not None else rows
                    associated, paths = expand(self._cross.native, seeds, plans[i]["cross"]["vector"],
                                               cross_filters, width, window, options, include_text)
                    elapsed[i] += sum(s["elapsed_us"] for s in paths.values())
                ranked = self._merge(rows, text, min_score, group, explain, by_image=by_image,
                                     associations=associated, shift=shifts[i])
                if ((group or i in duplicates) and len(ranked) < need and i in capped
                        and width < 10000 and pool is None):
                    retry.append(i)
                    continue
                hits = [self._decorate(hit, matches, score, explain, include_text)
                        for score, hit, matches in ranked[offset:need]]
                exhaustive = all(r["stats"]["exhaustive"] for r in rows.values())
                stats = {"plan": "fusion" if fused else names[0], "pool": width,
                         "candidate_pool_full": i in capped, "grouped": group,
                         "exhaustive": exhaustive and not (i in capped and (fused or group or i in duplicates)),
                         "channels": {k: v["stats"] for k, v in rows.items()}, "engine_us": elapsed[i]}
                if "cross" in names:
                    stats["cross_shift"] = shifts[i]
                if i in supplements:
                    stats["channels"]["other_sources"] = supplements[i]
                    stats["exhaustive"] &= supplements[i]["exhaustive"]
                if associate:
                    stats.update(plan="association", associated=len(associated), exhaustive=False)
                    stats["channels"].update(paths)
                    if visual_seed is not None:
                        stats["visual_seed_only"] = True
                        stats["channels"]["visual"] = visual_seed["stats"]
                answers[i] = {"hits": hits, "stats": stats}
            pending = retry
            width = min(10000, width * 2)
        return answers

    def search(self, text="", *, image=None, visual_vector=None, channel="auto", kind=None,
               extension=None, source_id=None, start_ms=None, until_ms=None, group_by_source=False,
               limit=10, offset=0, min_score=0.0, explain=True, include_text=True, pool=None,
               associate=False, association_window=None, calibrate_cross=True, **options):
        """With an image, auto searches pictures and CLIP passages, text searches only passages."""
        started = perf_counter_ns()
        self._validate(channel, limit, offset, min_score, pool, group_by_source, explain, include_text, calibrate_cross)
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text.encode("utf-8")) > 16384:
            raise ValueError("Text query exceeds 16384 UTF-8 bytes")
        if "vector" in options:
            raise ValueError("Use visual_vector for precomputed image queries or MemoryDB for raw vector queries")
        if visual_vector is not None and (image is not None or text.strip()):
            raise ValueError("Pass a visual_vector alone or an image with optional text")
        by_image = image is not None or visual_vector is not None
        if type(associate) is not bool:
            raise TypeError("associate must be a boolean")
        if association_window is not None:
            if type(association_window) is not int or not 1 <= association_window <= 2**63 - 1:
                raise ValueError("association_window must be positive integer seconds")
            associate = True
        if associate and (not by_image or not self._cross or channel == "visual"):
            raise ValueError("Associations require an image and cross-modal search, using auto, text or cross")
        if not by_image and channel == "cross":
            raise ValueError("Cross-modal search requires an image or visual_vector")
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
            inferred, has_images = self._scope(constraints)
            visual = channel == "visual" or by_image
            if visual and self.appearance is None:
                raise ValueError("This library has no visual encoder")
            if (self.appearance and (visual or (channel == "auto" and has_images
                    and text.strip() and (inferred is None or inferred in _PIXEL_KINDS)))):
                if visual_vector is None:
                    visual_vector = self.appearance.query(text, image)
                if visual_vector is not None:
                    names = self._image_channels(channel, inferred, has_images) if by_image else ["visual"]
                    if associate and "cross" not in names:
                        names.append("cross")
                    queries.update(self._image_plan(names, visual_vector))
                    if (associate and channel in ("text", "cross") and has_images and self._cross.count
                            and (not inferred or inferred in _PIXEL_KINDS)
                            and "mb.source" not in constraints.get("attrs", {})):
                        queries["visual_seed"] = {"vector": visual_vector}
                elif not queries:
                    raise ValueError("Provide an image, a color description or enable Chinese CLIP")
            encoded_us = (perf_counter_ns() - begin) / 1000
            cache_key = None
            if self._results.budget and limit <= 100:
                legacy_auto = by_image and channel == "auto" and not self._cross and compatible(self.appearance)
                cache_key = _result_key(queries, [text, options, limit, offset, pool, group_by_source, legacy_auto,
                                                  min_score, explain, include_text, associate, association_window,
                                                  calibrate_cross])
                saved = self._results.get(cache_key) if cache_key is not None else None
                if saved is not None:
                    stats = saved["stats"]
                    for counters in stats["channels"].values():
                        counters.update(plan="cache", scored=0, eligible_scored=0, expanded=0,
                                        candidate_budget=0, ef_used=0, elapsed_us=0)
                    stats.update(cache_hit=True, encode_us=encoded_us, engine_us=0,
                                 elapsed_us=(perf_counter_ns() - started) / 1000)
                    return saved
            answer, = self._execute([queries], options, text, by_image, limit, offset, min_score, pool,
                                    group_by_source, explain, include_text, calibrate_cross, associate, association_window)
            stats = answer["stats"]
            stats.update(encode_us=encoded_us, elapsed_us=(perf_counter_ns() - started) / 1000)
            if by_image and channel == "auto" and not self._cross and compatible(self.appearance):
                stats["can_upgrade"] = True
            if self._results.budget:
                stats["cache_hit"] = False
                if cache_key is not None:
                    self._results.put(cache_key, answer)
                    stats["elapsed_us"] = (perf_counter_ns() - started) / 1000
            return answer
