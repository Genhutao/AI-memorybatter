"""Crash-safe publication of a file generation across two independent Rust indexes."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from threading import RLock
import uuid

from .client import MemoryDB, MemoryDBError


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(encoder):
    if encoder is None:
        return None
    name = getattr(encoder, "model_id", None)
    if not isinstance(name, str) or not name:
        raise ValueError("A persistent embedding space must have a nonempty model_id")
    return [name, encoder.dimension]


def _row_id(generation, index):
    return f"{generation}:{index}"


class ResultCache:
    """Byte-limited serialized results under the collection lock, never persisted."""
    def __init__(self, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        self.budget = budget
        self.entries = OrderedDict()
        self.used = 0

    def clear(self):
        self.entries.clear()
        self.used = 0

    def get(self, key):
        payload = self.entries.get(key)
        if payload is None:
            return None
        self.entries.move_to_end(key)
        # Independent objects prevent a caller editing future responses.
        return json.loads(payload)

    def put(self, key, result):
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
        size = len(key) + len(payload)
        if size > self.budget:
            return
        while self.used + size > self.budget or len(self.entries) >= 4096:
            old_key, old = self.entries.popitem(last=False)
            self.used -= len(old_key) + len(old)
        self.entries[key] = payload
        self.used += size


def read_settings(path):
    """Read only the model identities. No importing or executing code from catalog fields."""
    path = Path(path).expanduser().resolve() / "media.sqlite3"
    if not path.is_file():
        return None
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        row = con.execute("SELECT value FROM config WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None
    finally:
        con.close()


class MediaStore:
    """Stage a fresh generation, publish it in SQLite, then retire the old rows.

    A retire-list entry is committed *before* writing any native row. After a
    crash the list contains either the incomplete new generation or the retired
    old one. Delete is idempotent even if just one index made it to disk.
    """
    def __init__(self, path, encoder, appearance, graph, cache_bytes):
        self.path = Path(path).expanduser().resolve() if path is not None else None
        self.encoder = encoder
        self.appearance = appearance
        self._lock = RLock()
        self._inside = self._closed = self._poisoned = False
        self._recent = OrderedDict()
        self._results = ResultCache(cache_bytes)
        self._text = self._visual = self._catalog = None
        self._settings = {"schema": 1, "text": _fingerprint(encoder), "visual": _fingerprint(appearance)}
        self._recovered = 0
        try:
            self._open(graph)
        except BaseException:
            self.close()
            raise

    def _open(self, graph):
        root = self.path
        catalog = ":memory:"
        text = visual = None
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
            if (root / "memory.wal").is_file() or (root / "archive.sqlite3").is_file():
                raise MemoryDBError("Choose a separate directory for MediaDB")
            catalog = root / "media.sqlite3"
            text, visual = root / "text.mbdb", root / "visual.mbdb"
            if catalog.exists():
                prior = read_settings(root)
                if prior and prior != self._settings:
                    raise MemoryDBError(f"Media model mismatch. Stored spaces: {prior}")
                if prior and (not (text / "memory.wal").is_file() or
                              (self.appearance and not (visual / "memory.wal").is_file())):
                    raise MemoryDBError("Incomplete media database, missing index log")
            elif (text / "memory.wal").is_file() or (visual / "memory.wal").is_file():
                raise MemoryDBError("Missing media catalog, refusing to adopt unidentified indexes")
        # Grid/color descriptors have broad neighborhoods. A compressed scan
        # keeps recall high without constructing a neighbor graph for each page.
        pixels = self.appearance is not None and self.appearance.model is None
        visual_graph = "sq4" if graph is None and pixels else graph
        text_graph = visual_graph if self.encoder is None else graph
        self._text = MemoryDB(text, dimension=self.encoder.dimension if self.encoder else 0, graph=text_graph)
        if self.appearance:
            self._visual = MemoryDB(visual, dimension=self.appearance.dimension, graph=visual_graph)
        self._catalog = con = sqlite3.connect(catalog, check_same_thread=False, isolation_level="IMMEDIATE")
        con.execute("PRAGMA synchronous = FULL")
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY CHECK(id=1),value TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY, generation TEXT UNIQUE NOT NULL,"
                        "parts INTEGER NOT NULL, images INTEGER NOT NULL, manifest TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS retire(generation TEXT PRIMARY KEY, parts INTEGER NOT NULL)")
            row = con.execute("SELECT value FROM config WHERE id = 1").fetchone()
            if row is None:
                if self._text.stats()["live"] or (self._visual and self._visual.stats()["live"]):
                    raise MemoryDBError("Media catalog has no identity for existing indexes")
                con.execute("INSERT INTO config VALUES(1,?)", (_json(self._settings),))
            elif json.loads(row[0]) != self._settings:
                raise MemoryDBError("Media model mismatch")
        self._recovered = self._reclaim()
        _, fragments, images = self._counts()
        self._image_count = images
        if fragments != self._text.stats()["live"] or images != (self._visual.stats()["live"] if self._visual else 0):
            raise MemoryDBError("Media catalog and index row counts differ")

    @contextmanager
    def _access(self):
        with self._lock:
            if self._closed:
                raise MemoryDBError("MediaDB is closed")
            if self._inside:
                raise MemoryDBError("Recursive MediaDB access is not allowed")
            if self._poisoned:
                raise MemoryDBError("Incomplete media write, reopen MediaDB to recover")
            self._inside = True
            try:
                yield
            finally:
                self._inside = False

    def __enter__(self):
        with self._access():
            return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            if self._inside:
                raise MemoryDBError("Cannot close during media operation")
            if self._closed:
                return
            self._closed = True
            self._recent.clear()
            self._results.clear()
            for db in (self._catalog, self._visual, self._text):
                if db is not None:
                    db.close()

    def _counts(self):
        return self._catalog.execute("SELECT COUNT(*),COALESCE(SUM(parts),0),COALESCE(SUM(images),0) "
                                     "FROM sources").fetchone()

    def _manifest(self, source_id):
        if source_id in self._recent:
            self._recent.move_to_end(source_id)
            return self._recent[source_id]
        result = self._catalog.execute("SELECT manifest FROM sources WHERE id=?", (source_id,)).fetchone()
        if result is None:
            return None
        row = json.loads(result[0])
        self._recent[source_id] = row
        if len(self._recent) > 512:
            self._recent.popitem(last=False)
        return row

    def _reclaim(self):
        con = self._catalog
        pending = list(con.execute("SELECT generation,parts FROM retire"))
        try:
            for prefix, total in pending:
                if con.execute("SELECT 1 FROM sources WHERE generation=?", (prefix,)).fetchone():
                    raise MemoryDBError("Retirement of a live generation is not allowed")
                for first in range(0, total, 1024):
                    ids = [_row_id(prefix, i) for i in range(first, min(total, first + 1024))]
                    self._text.apply(delete=ids)
                    if self._visual is not None:
                        self._visual.apply(delete=ids)
                with con:
                    con.execute("DELETE FROM retire WHERE generation=?", (prefix,))
        except BaseException:
            self._poisoned = True
            raise
        return len(pending)

    def _publish(self, manifest, batches):
        self._results.clear()
        source_id = manifest["id"]
        prefix = uuid.uuid4().hex
        con = self._catalog
        count = images = empty = reserved = 0
        try:
            for text_rows, visual_rows in batches:
                base = count
                for row in text_rows:
                    row["id"] = _row_id(prefix, count)
                    count += 1
                    if "\n" not in row["text"]:
                        empty += 1
                for offset, row in visual_rows:
                    row["id"] = _row_id(prefix, base + offset)
                images += len(visual_rows)
                # Commit a high-water mark before writing native rows. Recovery
                # deletes a superset, safe because IDs belong to this generation
                # and removing a never-written ID is a no-op. Avoid one extra
                # synchronous SQLite commit per batch of a large source.
                if count > reserved:
                    end = (count + 1023) // 1024 * 1024
                    with con:
                        if not reserved:
                            con.execute("INSERT INTO retire VALUES(?,?)", (prefix, end))
                        else:
                            con.execute("UPDATE retire SET parts=? WHERE generation=?", (end, prefix))
                    reserved = end
                self._text.apply(upsert=text_rows)
                if visual_rows:
                    self._visual.apply(upsert=[r for _, r in visual_rows])
            if not count:
                raise ValueError("The file produced no indexable segments")
            published = dict(manifest, parts=count, images=images, without_content_text=empty)
            old = self._manifest(source_id)
            with con:
                con.execute("INSERT INTO retire SELECT generation,parts FROM sources WHERE id=?", (source_id,))
                con.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?)",
                            (source_id, prefix, count, images, _json(published)))
                con.execute("DELETE FROM retire WHERE generation=?", (prefix,))
            self._image_count += images - (old["images"] if old else 0)
        finally:
            self._recent.pop(source_id, None)
            self._reclaim()
        return dict(published, unchanged=False)

    def delete(self, source_id):
        """Remove all indexed fragments of a source, leaving original files untouched."""
        with self._access():
            self._results.clear()
            old = self._manifest(source_id)
            with self._catalog as con:
                con.execute("INSERT INTO retire SELECT generation,parts FROM sources WHERE id=?", (source_id,))
                changed = con.execute("DELETE FROM sources WHERE id=?", (source_id,)).rowcount
            if old:
                self._image_count -= old["images"]
            self._recent.pop(source_id, None)
            self._reclaim()
            return bool(changed)

    def source(self, source_id):
        with self._access():
            result = self._manifest(source_id)
            return result.copy() if result else None

    def sources(self, *, offset=0, limit=100):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Use offset >= 0 and 1 <= limit <= 10000")
        with self._access():
            return [json.loads(r[0]) for r in self._catalog.execute(
                "SELECT manifest FROM sources ORDER BY id LIMIT ? OFFSET ?", (limit, offset))]

    def stats(self):
        with self._access():
            count, parts, images = self._counts()
            return {"files": count, "parts": parts, "images": images, "recovered": self._recovered,
                    "result_cache": {"budget": self._results.budget, "bytes": self._results.used,
                                     "entries": len(self._results.entries)},
                    "models": json.loads(_json(self._settings)), "text": self._text.stats(),
                    "visual": self._visual.stats() if self._visual else None}

    def checkpoint(self):
        with self._access():
            self._text.checkpoint()
            if self._visual:
                self._visual.checkpoint()

    def compact(self):
        with self._access():
            self._results.clear()
            self._text.compact()
            if self._visual:
                self._visual.compact()
