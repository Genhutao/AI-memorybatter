"""A local collection of sealed MemoryDB shards with bounded residency."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import heapq
from itertools import islice
import json
from operator import itemgetter
import os
from pathlib import Path
import re
import sqlite3
from threading import RLock
from time import perf_counter_ns
from typing import Iterable, Mapping, NamedTuple
import uuid
import weakref
from zlib import crc32

from .client import MemoryDB, MemoryDBError
from . import _routing


_APP_ID = 0x4D424152  # MBAR
_SCHEMA = 1
_PUBLIC = "name, live, min_timestamp, max_timestamp, log_bytes, snapshot_bytes"
_FILES = ("LOCK", "memory.wal", "memory.pending", "index.snap", "index.pending")
_TIME_OPTIONS = {"filter", "near", "min_score", "mode", "explain", "include_text",
                 "expand", "ef", "candidates"}
_MAX_ATTR_KEYS = 64
_MAX_ATTR_VALUES = 64
_MAX_SUMMARY_BYTES = 16 * 1024


class _Resident(NamedTuple):
    handle: MemoryDB
    snapshot_loaded: bool


class _AttributeSummary:
    """Bounded, exact distinct values. None means unknown, never absent."""

    def __init__(self):
        self.fields: dict[str, set[str] | None] | None = {}
        self.sizes: dict[str, int] = {}

    def observe(self, fields: Mapping) -> None:
        if self.fields is None:
            return
        for key, value in fields.items():
            if type(key) is not str or type(value) is not str:
                # For example JSON may coerce a numeric key to a string.
                self.fields = None
                return
            if key not in self.fields:
                if len(self.fields) == _MAX_ATTR_KEYS:
                    # We may infer absent keys only with a complete key set.
                    self.fields = None
                    return
                self.fields[key] = set()
                self.sizes[key] = 0
            values = self.fields[key]
            if values is None or value in values:
                continue
            self.sizes[key] += len(value.encode("utf-8"))
            if len(values) >= _MAX_ATTR_VALUES or self.sizes[key] > 4096:
                self.fields[key] = None
            else:
                values.add(value)

    def payload(self) -> bytes | None:
        if self.fields is None:
            return None
        data = {k: sorted(v) if v is not None else None for k, v in self.fields.items()}
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return encoded if len(encoded) <= _MAX_SUMMARY_BYTES else None


def _may_match(payload, checksum, attrs) -> bool | None:
    """Only False permits pruning. Missing or unreadable summaries remain eligible."""
    if (not isinstance(payload, bytes) or len(payload) > _MAX_SUMMARY_BYTES
            or crc32(payload) != checksum):
        return None
    try:
        summary = json.loads(payload)
    except (ValueError, RecursionError):
        return None
    if not isinstance(summary, dict):
        return None
    complete = True
    for key, value in attrs:
        if key not in summary:
            return False
        values = summary[key]
        if values is None:
            complete = False
        elif not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
            return None
        elif value not in values:
            return False
    return True if complete else None


def _name(value: str) -> str:
    # Names are labels, never filesystem paths. Keep them safe to export too.
    if (not isinstance(value, str) or not 1 <= len(value) <= 128
            or not re.fullmatch(r"[\w-][\w.-]*", value)
            or ".." in value or value.endswith(".")):
        raise MemoryDBError("invalid shard name")
    return value


def _timestamp(value: int) -> int:
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise MemoryDBError("timestamps must be signed 64-bit Unix seconds")
    return value


def _positive(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise MemoryDBError(f"{name} must be a positive integer")
    return value


def _sync_parent(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _discard_staging(directory: Path, identity: os.stat_result) -> None:
    """Best-effort cleanup before publication. Never recurse or follow links."""
    try:
        if (directory.resolve(strict=True) != directory
                or not os.path.samestat(identity, directory.stat())):
            return
        for filename in _FILES:
            path = directory / filename
            if path.is_file() and not path.is_symlink():
                path.unlink()
        directory.rmdir()  # Refuses unexpected files.
    except OSError:
        pass  # An orphan is not visible through the catalog.


def _close(catalog, handles) -> None:
    while handles:
        handles.popitem()[1].handle.close()
    catalog.close()


class Archive:
    """Stream records into immutable shards and search their merged local scores.

    Use a dedicated local directory and a single writer. Share one instance
    between threads. Operations on that instance are serialized to protect the
    native handles from eviction while they are in use.
    """

    def __init__(self, path: str | Path, *, dimension: int | None = None,
                 encoder=None, max_open: int = 2, graph: str | None = None):
        if graph is not None and graph not in ("hnsw", "flat"):
            raise MemoryDBError("archive graph must be 'hnsw' or 'flat'")
        if encoder is not None:
            if dimension is not None and dimension != encoder.dimension:
                raise MemoryDBError("dimension does not match encoder")
            dimension = encoder.dimension
        if dimension is not None and (type(dimension) is not int or not 0 <= dimension <= 16384):
            raise MemoryDBError("invalid vector dimension")
        self._max_open = _positive(max_open, "max_open")
        self._root = Path(path).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._handles: OrderedDict[str, _Resident] = OrderedDict()
        self._routes = OrderedDict()
        self._lock = RLock()
        self._active = False
        self.encoder = encoder
        catalog_path = self._root / "archive.sqlite3"
        if catalog_path.is_symlink():
            raise MemoryDBError("archive catalog must be a regular file")
        self._catalog = sqlite3.connect(catalog_path, check_same_thread=False)
        self._catalog.row_factory = sqlite3.Row
        self._cleanup = weakref.finalize(self, _close, self._catalog, self._handles)
        try:
            self.dimension, self._graph = self._initialize(dimension, graph)
            self._revision = self._catalog.execute("PRAGMA data_version").fetchone()[0]
        except BaseException:
            self._cleanup()
            raise

    def _initialize(self, requested: int | None, graph: str | None) -> tuple[int, str]:
        db = self._catalog
        db.execute("PRAGMA synchronous = FULL")
        with db:
            db.execute("BEGIN IMMEDIATE")
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if app_id == version == 0 and db.execute(
                "SELECT 1 FROM sqlite_master LIMIT 1"
            ).fetchone() is None:
                db.execute(f"PRAGMA application_id = {_APP_ID}")
                db.execute(f"PRAGMA user_version = {_SCHEMA}")
                db.execute("CREATE TABLE config(dimension INTEGER NOT NULL)")
                db.execute("INSERT INTO config VALUES (?)", (requested or 0,))
                db.execute("""
                    CREATE TABLE shards(
                        name TEXT PRIMARY KEY,
                        storage TEXT UNIQUE NOT NULL,
                        live INTEGER NOT NULL CHECK(live > 0),
                        min_timestamp INTEGER NOT NULL,
                        max_timestamp INTEGER NOT NULL CHECK(max_timestamp >= min_timestamp),
                        log_bytes INTEGER NOT NULL,
                        snapshot_bytes INTEGER NOT NULL
                    )""")
                db.execute("CREATE INDEX shard_start ON shards(min_timestamp)")
                db.execute("CREATE INDEX shard_end ON shards(max_timestamp)")
            elif (app_id, version) != (_APP_ID, _SCHEMA):
                raise MemoryDBError("unknown archive catalog or schema version")
            row = db.execute("SELECT dimension FROM config").fetchone()
            if row is None or type(row[0]) is not int or not 0 <= row[0] <= 16384:
                raise MemoryDBError("invalid dimension in archive catalog")
            if requested is not None and row[0] != requested:
                raise MemoryDBError(f"archive dimension is {row[0]}, requested {requested}")
            db.execute("CREATE INDEX IF NOT EXISTS shard_latest_v1 ON shards(max_timestamp DESC, name ASC)")
            # Additive, optional table. Old readers ignore it and old writers
            # create shards with no summary, which always take the safe path.
            db.execute("""
                CREATE TABLE IF NOT EXISTS shard_attrs_v1(
                    storage TEXT PRIMARY KEY, payload BLOB NOT NULL, checksum INTEGER NOT NULL
                ) WITHOUT ROWID""")
            db.execute("""
                CREATE TABLE IF NOT EXISTS shard_labels_v1(
                    storage TEXT PRIMARY KEY, payload BLOB NOT NULL, checksum INTEGER NOT NULL
                ) WITHOUT ROWID""")
            # Existing catalogs with shards predate flat storage. Keep their
            # graph to avoid rebuilding a complete index on every cold open.
            db.execute("""
                CREATE TABLE IF NOT EXISTS archive_graph_v1(
                    id INTEGER PRIMARY KEY CHECK(id=1), backend TEXT NOT NULL
                )""")
            stored = db.execute("SELECT backend FROM archive_graph_v1 WHERE id=1").fetchone()
            if stored is None:
                has_shards = db.execute("SELECT 1 FROM shards LIMIT 1").fetchone() is not None
                backend = "hnsw" if has_shards else (graph or "hnsw")
                db.execute("INSERT INTO archive_graph_v1 VALUES(1,?)", (backend,))
            else:
                backend = stored[0]
            if backend not in ("hnsw", "flat") or (graph is not None and graph != backend):
                raise MemoryDBError(f"archive graph is {backend!r}, requested {graph!r}")
            return row[0], backend

    @contextmanager
    def _access(self):
        with self._lock:
            if not self._cleanup.alive:
                raise MemoryDBError("closed archive")
            if self._active:
                raise MemoryDBError("reentrant archive operation")
            self._active = True
            try:
                yield
            finally:
                self._active = False

    def __enter__(self):
        with self._access():
            return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._active:
                raise MemoryDBError("cannot close during an archive operation")
            self._cleanup()

    def stats(self) -> dict:
        """Catalog totals and currently resident shard names, oldest first."""
        with self._access():
            row = self._catalog.execute("""
                SELECT count(*) AS shards_total, coalesce(sum(live), 0) AS live,
                       min(min_timestamp) AS min_timestamp, max(max_timestamp) AS max_timestamp,
                       coalesce(sum(log_bytes), 0) AS log_bytes,
                       coalesce(sum(snapshot_bytes), 0) AS snapshot_bytes
                FROM shards
            """).fetchone()
            return dict(row, dimension=self.dimension, graph=self._graph, max_open=self._max_open,
                        open_shards=list(self._handles))

    def shards(self) -> list[dict]:
        with self._access():
            return [dict(r) for r in self._catalog.execute(
                f"SELECT {_PUBLIC} FROM shards ORDER BY name"
            )]

    def _make_room(self):
        if len(self._handles) >= self._max_open:
            self._handles.popitem(last=False)[1].handle.close()

    def add_shard(self, name: str, records: Iterable[Mapping], batch_size: int = 512,
                  *, checkpoint: bool = True) -> dict:
        """Publish one nonempty shard. IDs must be unique within this shard."""
        name = _name(name)
        _positive(batch_size, "batch_size")
        if type(checkpoint) is not bool:
            raise MemoryDBError("checkpoint must be a bool")
        with self._access():
            if self._catalog.execute(
                "SELECT 1 FROM shards WHERE name = ?", (name,)
            ).fetchone():
                raise MemoryDBError(f"shard already exists: {name}")
            self._make_room()
            storage = f"part-{uuid.uuid4().hex}"
            directory = self._root / storage
            directory.mkdir()
            identity = directory.stat()
            try:
                info, summary, labels = self._build(directory, records, batch_size, checkpoint)
                _sync_parent(self._root)
            except BaseException:
                _discard_staging(directory, identity)
                raise
            # SQLite is the sole publication point. Leave an orphan on ambiguous
            # commit failures rather than risk deleting a committed shard.
            with self._catalog:
                self._catalog.execute("""
                    INSERT INTO shards(name, storage, live, min_timestamp, max_timestamp,
                                       log_bytes, snapshot_bytes)
                    VALUES (:name, :storage, :live, :min_timestamp, :max_timestamp,
                            :log_bytes, :snapshot_bytes)
                """, dict(info, name=name, storage=storage))
                if summary is not None:
                    self._catalog.execute(
                        "INSERT INTO shard_attrs_v1 VALUES (?, ?, ?)",
                        (storage, summary, crc32(summary)),
                    )
                self._catalog.execute(
                    "INSERT INTO shard_labels_v1 VALUES (?, ?, ?)",
                    (storage, labels, crc32(labels)),
                )
            self._routes.clear()
            return dict(info, name=name)

    def _build(self, directory: Path, records: Iterable[Mapping],
               batch_size: int, checkpoint: bool) -> tuple[dict, bytes | None, bytes]:
        count = 0
        low, high = (1 << 63) - 1, -(1 << 63)
        batch = []
        summary = _AttributeSummary()
        with MemoryDB(directory, dimension=self.dimension, encoder=self.encoder, graph=self._graph) as handle:
            for record in records:
                if not isinstance(record, Mapping):
                    raise TypeError("records must yield mappings")
                row = dict(record)
                if "attrs" in row:
                    if not isinstance(row["attrs"], Mapping):
                        raise MemoryDBError("attrs must be a mapping of strings")
                    # The producer may reuse a mutable mapping between yields.
                    # Observe and submit exactly the same copy to the engine.
                    row["attrs"] = dict(row["attrs"])
                    summary.observe(row["attrs"])
                timestamp = _timestamp(row.get("timestamp", 0))
                low, high = min(low, timestamp), max(high, timestamp)
                count += 1
                batch.append(row)
                if len(batch) == batch_size:
                    handle.apply(upsert=batch)
                    batch.clear()
            if batch:
                handle.apply(upsert=batch)
            if not count:
                raise MemoryDBError("cannot publish an empty shard")
            stats = handle.stats()
            # The native batch check covers duplicates inside one batch. The
            # live count catches duplicates across batches without a Python set.
            if stats["live"] != count:
                raise MemoryDBError("repeated ID across batches")
            labels = _routing.encode_summaries(handle)
            if checkpoint:
                handle.checkpoint()
        info = dict(live=count, min_timestamp=low, max_timestamp=high,
                    log_bytes=stats["log_bytes"],
                    snapshot_bytes=(directory / "index.snap").stat().st_size if checkpoint else 0)
        return info, summary.payload(), labels

    def _lookup(self, name: str) -> sqlite3.Row:
        row = self._catalog.execute(
            "SELECT * FROM shards WHERE name = ?", (_name(name),)
        ).fetchone()
        if row is None:
            raise MemoryDBError(f"unknown shard: {name}")
        return row

    def _open(self, row: sqlite3.Row) -> _Resident:
        name = row["name"]
        if name in self._handles:
            self._handles.move_to_end(name)
            return self._handles[name]
        storage = row["storage"]
        if not isinstance(storage, str) or not re.fullmatch(r"part-[0-9a-f]{32}", storage):
            raise MemoryDBError("invalid shard location")
        directory = self._root / storage
        wal = directory / "memory.wal"
        # The native open API can create a missing database. A missing sealed
        # shard must fail instead of being silently replaced by an empty one.
        if (not directory.is_dir() or directory.resolve() != directory
                or any((directory / filename).is_symlink() for filename in _FILES)
                or not wal.is_file() or wal.stat().st_size != row["log_bytes"]):
            raise MemoryDBError(f"missing, modified or unsafe shard: {name}")
        self._make_room()
        handle = MemoryDB(directory, dimension=self.dimension, graph=self._graph)
        try:
            stats = handle.stats()
            if stats["live"] != row["live"]:
                raise MemoryDBError(f"shard row count changed: {name}")
            self._handles[name] = _Resident(handle, stats["snapshot_loaded"])
        except BaseException:
            handle.close()
            raise
        return self._handles[name]

    def preload(self, shards: Iterable[str] | str) -> dict:
        """Load specified shards now. Report original snapshot use even on cache hits."""
        started = perf_counter_ns()
        with self._access():
            if isinstance(shards, str):
                shards = [shards]
            try:
                names = iter(shards)
            except TypeError as exc:
                raise MemoryDBError("preload requires a shard name or iterable of names") from exc
            requested = {}
            for name in names:
                requested[_name(name)] = None
                if len(requested) > self._max_open:
                    raise MemoryDBError(f"requested more than max_open={self._max_open} shards")
            # Validate every name before touching the LRU. Protect requested
            # resident entries even when the first requested shard is cold.
            rows = [self._lookup(name) for name in requested]
            previous = list(self._handles)
            for name in requested:
                if name in self._handles:
                    self._handles.move_to_end(name)
            details = {}
            hits = 0
            for row in rows:
                name = row["name"]
                cached = name in self._handles
                before = perf_counter_ns()
                resident = self._open(row)
                elapsed = (perf_counter_ns() - before) / 1000
                hits += int(cached)
                source = "cache" if cached else ("snapshot" if resident.snapshot_loaded else "wal")
                details[name] = dict(cached=cached, open_us=elapsed, source=source,
                                     snapshot_loaded=resident.snapshot_loaded, live=row["live"])
            return dict(max_open=self._max_open, cache_hits=hits, cold_opens=len(rows) - hits,
                        open_shards=list(self._handles),
                        evicted=[name for name in previous if name not in self._handles],
                        open_us=sum(item["open_us"] for item in details.values()),
                        shards=details, elapsed_us=(perf_counter_ns() - started) / 1000)

    def get(self, shard: str, id: str) -> dict | None:
        """Fetch the original record by (shard, id), or None for a missing ID."""
        with self._access():
            return self._open(self._lookup(shard)).handle.get(id)

    def _by_summary(self, rows: list[sqlite3.Row], values, *, labels=False) -> tuple[list[sqlite3.Row], int]:
        """Exclude only proven nonmatches. Never retain payloads in route cache."""
        table = "shard_labels_v1" if labels else "shard_attrs_v1"
        match = _routing.may_match if labels else _may_match
        kept = []
        fallback = 0
        for start in range(0, len(rows), 128):
            part = rows[start:start + 128]
            ids = [row["storage"] for row in part]
            slots = ",".join("?" for _ in ids)
            summaries = self._catalog.execute(
                f"SELECT storage, payload, checksum FROM {table} WHERE storage IN ({slots})",
                ids,
            )
            verdicts = {key: match(data, crc, values) for key, data, crc in summaries}
            for row in part:
                verdict = verdicts.get(row["storage"])
                if verdict is not False:
                    kept.append(row)
                    fallback += int(verdict is None)
        return kept, fallback

    def _route(self, shards, filters: Mapping, latest=None) -> tuple[list[sqlite3.Row], dict]:
        if not isinstance(filters, Mapping):
            raise MemoryDBError("filter must be a mapping")
        start, stop = filters.get("from"), filters.get("until")
        if start is not None:
            _timestamp(start)
        if stop is not None:
            _timestamp(stop)
        if start is not None and stop is not None and start >= stop:
            raise MemoryDBError("from must be less than until")
        names = None
        if shards is not None:
            values = [shards] if isinstance(shards, str) else shards
            names = tuple(dict.fromkeys(_name(name) for name in values))
        fields = filters.get("attrs")
        attrs = ()
        if fields and isinstance(fields, Mapping) and all(
            type(k) is str and type(v) is str for k, v in fields.items()
        ):
            attrs = tuple(sorted(fields.items()))
        # Cache *routes*, never queries, rankings or document text. SQLite's
        # data_version changes on commits made by another connection.
        labels = _routing.label_key(filters)
        key = (names, start, stop, attrs, labels, latest)
        if self._routes:
            revision = self._catalog.execute("PRAGMA data_version").fetchone()[0]
            if self._revision != revision:
                self._routes.clear()
                self._revision = revision
            elif key in self._routes:
                self._routes.move_to_end(key)
                rows, stats = self._routes[key]
                return list(rows), dict(stats, route_cached=True)
        total = self._catalog.execute("SELECT count(*) FROM shards").fetchone()[0]
        skipped = 0
        if latest is not None:
            # Each nonempty shard supplies a guaranteed hit at its maximum.
            # Its first hit also precedes all equal-time hits in shards whose
            # names sort later. No shard past the first k can affect Top-k.
            selected = list(self._catalog.execute(
                "SELECT * FROM shards ORDER BY max_timestamp DESC, name ASC LIMIT ?", (latest,)
            ))
            named = total
            skipped = total - len(selected)
        elif names is None:
            clauses, params = [], []
            if start is not None:
                clauses.append("max_timestamp >= ?")
                params.append(start)
            if stop is not None:
                clauses.append("min_timestamp < ?")
                params.append(stop)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            selected = list(self._catalog.execute("SELECT * FROM shards" + where, params))
            named = total
        else:
            named = len(names)
            selected = []
            for name in names:
                row = self._lookup(name)
                if start is not None and row["max_timestamp"] < start:
                    continue
                if stop is not None and row["min_timestamp"] >= stop:
                    continue
                selected.append(row)
        time_matches = len(selected)
        fallback = 0
        if attrs:
            selected, fallback = self._by_summary(selected, attrs)
        attr_matches = len(selected)
        labels_fallback = 0
        if labels and selected:
            selected, labels_fallback = self._by_summary(selected, _routing.probes(labels), labels=True)
        stats = dict(shards_total=total, shards_searched=len(selected),
                     pruned_by_name=total - named, pruned_by_time=named - time_matches - skipped,
                     pruned_by_attrs=time_matches - attr_matches, attrs_fallback=fallback,
                     pruned_by_labels=attr_matches - len(selected), labels_fallback=labels_fallback,
                     pruned_by_rank=skipped,
                     route_cached=False)
        if (len(selected) <= 32 and (names is None or len(names) <= 32)
                and sum(len(v) for group in labels for v in group) <= 4096
                and sum(map(len, labels)) <= 128
                and len(attrs) <= 32 and sum(len(k) + len(v) for k, v in attrs) <= 4096):
            self._routes[key] = tuple(selected), stats.copy()
            if len(self._routes) > 64:
                self._routes.popitem(last=False)
        return selected, stats

    def search(self, text: str = "", *, shards: Iterable[str] | str | None = None,
               **options) -> dict:
        """Search selected shards, then apply offset and limit to the global merge."""
        started = perf_counter_ns()
        with self._access():
            limit = _positive(options.pop("limit", 10), "limit")
            offset = options.pop("offset", 0)
            if type(offset) is not int or offset < 0 or offset + limit > 10_000:
                raise MemoryDBError("offset must be nonnegative and offset + limit <= 10000")
            need = limit + offset
            filters = options.get("filter", {})
            if not isinstance(text, str):
                raise TypeError("text must be a string")
            near = options.get("near")
            temporal = not text and options.keys() <= _TIME_OPTIONS and (
                near is None or isinstance(near, Mapping) and type(near.get("at")) is int
            )
            if options.get("feedback") is not None:
                # Example IDs have meaning only inside one shard. Even when a
                # time range is empty, validate against the actual example set.
                if not isinstance(shards, str):
                    raise MemoryDBError("feedback requires one explicit shard name as a string")
                rows, stats = self._route(shards, {})
            else:
                latest = need if temporal and near is None and shards is None and not filters else None
                rows, stats = self._route(shards, filters, latest)
            stats.update(plan="archive", exhaustive=True, cold_opens=0, cache_hits=0,
                         scored=0, eligible_scored=0, expanded=0, encode_us=0.0,
                         open_us=0.0, engine_us=0.0, shards={})
            auto_vector = options.get("vector") is None and self.encoder is not None and text.strip()
            if not rows:
                # Validate unknown options, filters and vector dimensions even
                # for empty routes. No disk shard is opened or query encoded.
                if auto_vector:
                    # Only the presence of this signal matters for validation.
                    options["vector"] = [1.0] + [0.0] * (self.dimension - 1)
                with MemoryDB(dimension=self.dimension) as empty:
                    empty.search(text, limit=need, **options)
            elif auto_vector:
                before = perf_counter_ns()
                vector, = self.encoder.encode([text], query=True)
                options["vector"] = vector
                stats["encode_us"] = (perf_counter_ns() - before) / 1000
            if temporal:
                # With only hard filters, recency or distance to the anchor is
                # monotone. A shard interval gives an optimistic bound even if
                # no record at its endpoint survives those filters.
                stats["plan"] = "archive_time"
                start, stop = filters.get("from"), filters.get("until")

                def best_possible(r):
                    low, high = r["min_timestamp"], r["max_timestamp"]
                    if start is not None:
                        low = max(low, start)
                    if stop is not None:
                        high = min(high, stop - 1)
                    return -high if near is None else max(low - near["at"], near["at"] - high, 0)

                if len(rows) > 1:
                    rows.sort(key=lambda r: (best_possible(r), r["name"] not in self._handles, r["name"]))
            elif len(rows) > 1:
                # Use already resident shards before evicting them to load more.
                rows.sort(key=lambda r: (r["name"] not in self._handles, r["name"]))
            ranked = []
            for position, row in enumerate(rows):
                if temporal and len(ranked) >= need:
                    last = ranked[-1][1]["timestamp"]
                    cutoff = -last if near is None else abs(last - near["at"])
                    if best_possible(row) > cutoff:  # Include ties for stable paging.
                        stats["pruned_by_rank"] += len(rows) - position
                        stats["shards_searched"] = position
                        break
                name = row["name"]
                cached = name in self._handles
                stats["cache_hits" if cached else "cold_opens"] += 1
                before = perf_counter_ns()
                resident = self._open(row)
                load = (perf_counter_ns() - before) / 1000
                result = resident.handle.search(text, limit=need, **options)
                local = result["stats"]
                stats["shards"][name] = dict(local, cached=cached, open_us=load,
                                             snapshot_loaded=resident.snapshot_loaded)
                stats["open_us"] += load
                stats["engine_us"] += local["elapsed_us"]
                stats["exhaustive"] &= local["exhaustive"]
                for key in ("scored", "eligible_scored", "expanded"):
                    stats[key] += local[key]
                if len(rows) == 1:
                    # Preserve native order without rebuilding keys for a sort
                    # that cannot change the order of a single shard.
                    hits = result["hits"][offset:]
                    for hit in hits:
                        hit["shard"] = name
                    stats["elapsed_us"] = (perf_counter_ns() - started) / 1000
                    return {"hits": hits, "stats": stats}
                # Use the engine's effective f32 weight. A tiny positive value
                # in Python can round to zero, disabling native time tie-breaking.
                anchor = near["at"] if near and local["active_weights"]["time"] > 0 else None
                batch = []
                for index, hit in enumerate(result["hits"]):
                    hit["shard"] = name
                    timestamp = hit["timestamp"]
                    distance = abs(timestamp - anchor) if anchor is not None else 0
                    key = (-hit["score"], distance, -timestamp, name, index)
                    batch.append((key, hit))
                # Shard pages are sorted. Keep only the top offset+limit between
                # shards instead of retaining every shard's full page.
                ranked = (list(islice(heapq.merge(ranked, batch, key=itemgetter(0)), need))
                          if ranked else batch)
            hits = [hit for _, hit in ranked[offset:]]
            stats["elapsed_us"] = (perf_counter_ns() - started) / 1000
            return {"hits": hits, "stats": stats}
