# SPDX-License-Identifier: GPL-3.0-only
"""CLIP text passages. A displayed hit always has the original fragment ID."""
from __future__ import annotations

from array import array
from collections import Counter
from itertools import islice
from math import isfinite

from .client import MemoryDB, MemoryDBError
from .vision import VisionEncoder


def compatible(appearance):
    return appearance is not None and callable(getattr(appearance.model, "encode_text", None))


def excluding_source(constraints, origin):
    """Add a source exclusion without mutating the caller's lists or exceeding native limits."""
    exclusions = dict(constraints.get("exclude_attrs", {}))
    if (len(exclusions) >= 1024 and "mb.source" not in exclusions) or sum(map(len, exclusions.values())) >= 1024:
        return None
    exclusions["mb.source"] = [*exclusions.get("mb.source", ()), origin]
    return dict(constraints, exclude_attrs=exclusions)


def content_text(row):
    """Return only the body, including when a POSIX filename contains a newline."""
    name = row["attrs"]["mb.name"]
    text = row["text"]
    if text == name:
        return ""
    if not text.startswith(name + "\n"):
        raise MemoryDBError("Fragment title and stored source name differ")
    return text[len(name) + 1:]


def cross_query(vector, appearance):
    """Remove the HSV tail from a MediaDB image vector. Native search normalizes it."""
    if isinstance(vector, (str, bytes, bytearray)) or len(vector) != appearance.dimension:
        raise ValueError(f"Expected a {appearance.dimension}-dimensional MediaDB image vector")
    if getattr(vector, "ndim", 1) != 1:
        raise ValueError("Expected a one-dimensional image vector")
    packed = array("f", vector)
    if not all(map(isfinite, packed)):
        raise ValueError("Image vectors must be finite")
    semantic = packed[:appearance.model.dimension]
    if not any(semantic):
        raise ValueError("Image vector contains no image embedding")
    return semantic


def _encode(model, texts):
    if hasattr(model, "encode_passages"):
        yield from model.encode_passages(texts)
    else:
        # Small user-supplied encoders can provide just encode_text.
        for i, text in enumerate(texts):
            yield i, 0, len(text), model.encode_text(text)


def _pages(iterable, size):
    stream = iter(iterable)
    while batch := list(islice(stream, size)):
        yield batch


class CrossIndex:
    """The first passage shares its parent's ID. Additional windows get a private suffix.

    Only multi-window fragments need side metadata. As in MediaStore, a durable
    upper bound is registered before writes so even a partial batch is reclaimable.
    """
    def __init__(self, path, con, model, graph):
        self.con, self.model = con, model
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS cross_docs("
                        "generation TEXT PRIMARY KEY, parts INTEGER NOT NULL, windows INTEGER NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS cross_extra("
                        "parent TEXT PRIMARY KEY, generation TEXT NOT NULL, n INTEGER NOT NULL)")
            con.execute("CREATE INDEX IF NOT EXISTS cross_by_generation ON cross_extra(generation)")
        # Broad image-to-passage neighborhoods benefit from an SQ4 shortlist.
        # Keep original vectors for scoring, and honor explicit graph overrides.
        self.native = MemoryDB(path, dimension=model.dimension, graph="sq4" if graph is None else graph)
        self.count = 0
        self._mean = None

    def calibrate(self, vector):
        """Reduce affinity to features common to many passages, without training on queries.

        Project out part of the corpus-mean direction. The second return value
        is the change in average cosine, used only to align fusion scales.
        """
        if not isinstance(self.model, VisionEncoder) or self.count <= 64:
            return vector, 0.0
        import numpy as np
        if self._mean is None:
            self._mean = np.asarray(self.native.vector_mean(), dtype=np.float64)
        mean = self._mean
        power = float(mean @ mean)
        if power < 1e-10:
            return vector, 0.0
        query = np.asarray(vector, dtype=np.float64)
        query /= np.linalg.norm(query)
        affinity = float(query @ mean)
        if affinity <= 0:
            return vector, 0.0
        # Ramp up gradually as the collection becomes representative.
        fraction = min(1.0, (self.count - 64) / 448) / 3
        query -= (fraction * affinity / power) * mean
        query /= np.linalg.norm(query)
        return query.astype(np.float32), max(0.0, affinity - float(query @ mean))

    def check(self):
        count, missing = self.con.execute(
            "SELECT COALESCE(SUM(d.windows),0), COUNT(*)-COUNT(d.windows) FROM sources s "
            "LEFT JOIN cross_docs d ON s.generation=d.generation AND s.parts=d.parts").fetchone()
        if missing or self.native.stats()["live"] != count:
            raise MemoryDBError("Media catalog and cross-modal index row counts differ")
        self.count = count

    def record(self, generation, parts, windows):
        self.con.execute("INSERT INTO cross_docs VALUES(?,?,?)", (generation, parts, windows))

    def add(self, generation, rows):
        counts = {generation: 0}
        self.add_many(rows, counts)
        return counts[generation]

    def add_many(self, rows, counts):
        """Encode across source boundaries, tally windows by immutable generation."""
        inputs = [(r, body) for r in rows if (body := content_text(r)).strip()]
        if not inputs:
            return
        self._mean = None
        sizes = [0] * len(inputs)
        passages = _encode(self.model, [text for _, text in inputs])
        for batch in _pages(passages, 128):
            docs = []
            changed = {}
            for i, start, end, vector in batch:
                row, text = inputs[i]
                if not 0 <= start < end <= len(text):
                    raise ValueError("Encoder returned an invalid passage span")
                parent = row["id"]
                generation = parent.partition(":")[0]
                counts[generation] += 1
                index = sizes[i]
                sizes[i] += 1
                if index:
                    changed[parent] = (generation, sizes[i])
                attrs = dict(row["attrs"])
                attrs["mb.span_start"] = str(start)
                attrs["mb.span_end"] = str(end)
                if start or end < len(text):
                    attrs["mb.span_partial"] = "1"
                # Keep only the indexed passage in the extra index, even when
                # a long fragment yields hundreds of overlapping windows.
                docs.append(dict(row, id=f"{parent}#{index}" if index else parent, attrs=attrs,
                                 text=attrs["mb.name"] + "\n" + text[start:end], vector=vector))
            if changed:
                with self.con:
                    self.con.executemany("INSERT OR REPLACE INTO cross_extra VALUES(?,?,?)",
                                         ((key, gen, n) for key, (gen, n) in changed.items()))
            self.native.apply(upsert=docs)

    def remove_many(self, generations):
        self._mean = None
        def keys():
            for generation, parts in generations:
                for i in range(parts):
                    yield f"{generation}:{i}"
                extra = self.con.execute("SELECT parent,n FROM cross_extra WHERE generation=?", (generation,))
                for parent, n in extra:
                    for i in range(1, n):
                        yield f"{parent}#{i}"
        for batch in _pages(keys(), 1024):
            self.native.apply(delete=batch)
        with self.con:
            ids = [(gen,) for gen, _ in generations]
            self.con.executemany("DELETE FROM cross_extra WHERE generation=?", ids)
            self.con.executemany("DELETE FROM cross_docs WHERE generation=?", ids)

    def backfill(self, text):
        # An interrupted upgrade is still a v1 collection. Discard only the
        # staging rows registered by this code, never adopt an unknown index.
        while pending := self.con.execute("SELECT generation,parts FROM cross_docs LIMIT 1024").fetchall():
            self.remove_many(pending)
        state = self.native.stats()
        if state["live"]:
            raise MemoryDBError("Unidentified cross-modal index, refusing to adopt it")
        if state["tombstones"]:
            # Do not carry an interrupted upgrade's deleted rows into SQ4.
            self.native.compact()
        files = self.con.execute("SELECT generation,parts FROM sources ORDER BY id")
        for group in _pages(files, 128):
            # Journal a bounded group before writing its first native batch.
            # Small notes can then share tokenizer, ONNX and WAL batches.
            counts = {generation: 0 for generation, _ in group}
            with self.con:
                self.con.executemany("INSERT INTO cross_docs VALUES(?,?,0)", group)
            originals = (text.get(f"{generation}:{i}") for generation, parts in group for i in range(parts))
            for rows in _pages(originals, 64):
                if any(r is None for r in rows):
                    raise MemoryDBError("A source fragment is missing from the text index")
                self.add_many(rows, counts)
            with self.con:
                self.con.executemany("UPDATE cross_docs SET windows=? WHERE generation=?",
                                     ((n, key) for key, n in counts.items()))
        self.check()
        self.native.checkpoint()

    def filters(self, constraints):
        """Translate public fragment filters to private window IDs before ranking."""
        if not (constraints.get("ids") or constraints.get("exclude_ids")):
            return constraints
        result = dict(constraints)
        for field in ("ids", "exclude_ids"):
            if not constraints.get(field):
                continue
            ids = constraints[field]
            if not isinstance(ids, (list, tuple)) or any(not isinstance(i, str) or "#" in i for i in ids):
                raise ValueError("Use a list of public fragment IDs for cross-modal filtering")
            expanded = list(ids)
            for parent in ids:
                row = self.con.execute("SELECT n FROM cross_extra WHERE parent=?", (parent,)).fetchone()
                if row:
                    expanded.extend(f"{parent}#{j}" for j in range(1, row[0]))
                if len(expanded) > 1024:
                    raise ValueError("Too many passage IDs, narrow the filter to at most 1024 windows")
            result[field] = expanded
        return result

    def complete_groups(self, response, query, params, need):
        """Fill missing sources without repeatedly returning a nearly full-corpus file.

        Keep its strongest hits, then search the small complement with every
        caller constraint intact. A capped complement can still be widened.
        """
        hits = response["hits"]
        sources = Counter(h["attrs"]["mb.source"] for h in hits)
        if len(sources) >= need:
            return False, None
        source, count = sources.most_common(1)[0]
        if count * 2 <= len(hits):
            return False, None
        first = next(h for h in hits if h["attrs"]["mb.source"] == source)
        generation = first["id"].partition(":")[0]
        windows, = self.con.execute("SELECT windows FROM cross_docs WHERE generation=?", (generation,)).fetchone()
        remaining = self.count - windows
        if not remaining or "mb.source" in params["filter"].get("attrs", {}):
            return True, None
        if remaining > 2048 or windows <= remaining:
            return False, None
        hard = excluding_source(params["filter"], source)
        if hard is None:
            return False, None
        limit = min(params["limit"], remaining)
        other = self.native.search(**query, **dict(params, filter=hard, limit=limit))
        # Keep the original pool first for score/time ties. collapse() below
        # removes any overlapping windows before ranking and pagination.
        hits.extend(other["hits"])
        hits.sort(key=lambda h: (-h["score"], -h["timestamp"]))
        done = limit == remaining or len(other["hits"]) < limit
        return done, other["stats"]

    @staticmethod
    def collapse(response):
        """Best matching window per parent in native rank order."""
        found = {}
        for row in response["hits"]:
            parent = row["id"].partition("#")[0]
            if parent in found:
                continue
            row["id"] = parent
            attrs = row["attrs"]
            row["_span"] = (int(attrs.pop("mb.span_start")), int(attrs.pop("mb.span_end")))
            row["_partial"] = attrs.pop("mb.span_partial", None) is not None
            found[parent] = row
        response["hits"] = list(found.values())
        return response
