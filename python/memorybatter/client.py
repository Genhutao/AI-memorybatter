"""Synchronous Python interface to the thread-safe Rust engine."""

from __future__ import annotations

import ctypes as ct
from array import array
from functools import lru_cache
from itertools import islice
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping
import weakref


class MemoryDBError(ValueError):
    """The engine rejected a request or failed to open or update the database."""


def _encode(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _response(lib, ptr):
    if not ptr:
        raise MemoryDBError("null native response")
    try:
        response = json.loads(ct.string_at(ptr))
    finally:
        lib.mb_free(ptr)
    if not response["ok"]:
        raise MemoryDBError(response["error"])
    return response["result"]


@lru_cache(maxsize=1)
def _library():
    name = {"win32": "memorybatter.dll", "darwin": "libmemorybatter.dylib"}.get(
        sys.platform, "libmemorybatter.so"
    )
    here = Path(__file__).resolve()
    configured = os.environ.get("MEMORYBATTER_LIBRARY")
    candidates = [Path(configured).expanduser().resolve()] if configured else [
        here.parent / name, here.parents[2] / "target" / "release" / name,
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"Build with 'cargo build --release' or set MEMORYBATTER_LIBRARY to {name}."
        )
    lib = ct.CDLL(str(path))
    lib.mb_open.argtypes = [ct.c_char_p]
    lib.mb_open.restype = ct.c_void_p
    lib.mb_execute.argtypes = [ct.c_uint64, ct.c_char_p, ct.POINTER(ct.c_float), ct.c_size_t]
    lib.mb_execute.restype = ct.c_void_p
    lib.mb_close.argtypes = [ct.c_uint64]
    lib.mb_close.restype = None
    lib.mb_free.argtypes = [ct.c_void_p]
    lib.mb_free.restype = None
    return lib


class MemoryDB:
    """An in-memory or persistent database. A supplied encoder fills missing vectors.

    Reuse this object across requests. Calls may overlap in different threads.
    The same persistent directory cannot be opened by a second handle.
    """

    def __init__(self, path: str | Path | None = None, *, dimension: int | None = None,
                 encoder=None, graph: Mapping | str | None = None):
        if encoder is not None:
            if dimension is not None and dimension != encoder.dimension:
                raise ValueError("dimension does not match encoder")
            dimension = encoder.dimension
        self.dimension = 0 if dimension is None else dimension
        self.encoder = encoder
        self._lib = _library()
        opts = {"path": str(Path(path).expanduser()) if path is not None else None,
                "dimension": self.dimension}
        if isinstance(graph, str):
            if graph == "flat":
                opts["graph"] = {"m": 0, "ef_construction": 0}
            elif graph == "sq4":
                opts["graph"] = {"m": 0, "ef_construction": 4}
            elif graph != "hnsw":
                raise MemoryDBError("graph must be 'hnsw', 'flat', 'sq4' or a configuration mapping")
        elif graph is not None:
            opts["graph"] = dict(graph)
        self._id = _response(self._lib, self._lib.mb_open(_encode(opts)))
        self._cleanup = weakref.finalize(self, self._lib.mb_close, self._id)

    def __enter__(self):
        if not self._cleanup.alive:
            raise MemoryDBError("closed handle")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._cleanup()

    def _call(self, op: str, *, _binary=None, **args):
        if not self._cleanup.alive:
            raise MemoryDBError("closed handle")
        data = _encode({"op": op, **args})
        length = 0
        buf = None
        if _binary is not None:
            length = len(_binary)
            expected = self.dimension * (len(args["vector_rows"]) if "vector_rows" in args else 1)
            if length != expected or length == 0:
                raise MemoryDBError(f"expected {expected} nonzero-length vector components, got {length}")
            # Construct the float buffer in C. Expanding hundreds of arguments
            # into the ctypes constructor is significantly slower for embeddings.
            try:
                view = memoryview(_binary)
            except TypeError:
                view = None
            if "vector_rows" in args:
                # Private, contiguous 'f' storage made by _pack. Keep the array
                # live through mb_execute without copying an entire batch again.
                buf = ct.byref(ct.c_float.from_buffer(_binary))
            elif (view is not None and view.ndim == 1 and view.format == "f"
                    and view.c_contiguous and view.itemsize == 4):
                buf = (ct.c_float * length).from_buffer_copy(view)
            else:
                buf = (ct.c_float * length).from_buffer(array("f", _binary))
        return _response(self._lib, self._lib.mb_execute(self._id, data, buf, length))

    def _prepare(self, rows: Iterable[Mapping], *, query: bool, binary=False) -> list[dict]:
        items = [dict(row) for row in rows]
        missing = []
        for item in items:
            if "text" in item and not isinstance(item["text"], str):
                raise MemoryDBError("text must be a string")
            if item.get("vector") is not None:
                if not binary and hasattr(item["vector"], "tolist"):
                    item["vector"] = item["vector"].tolist()
            elif self.encoder is not None and item.get("text", "").strip():
                missing.append(item)
        if missing:
            vectors = self.encoder.encode([row["text"] for row in missing], query=query)
            for row, vector in zip(missing, vectors, strict=True):
                row["vector"] = vector.tolist() if not binary and hasattr(vector, "tolist") else vector
        return items

    def _pack(self, items: list[dict]) -> dict:
        """Extract dense vectors from private request copies, preserving sparse row IDs."""
        indices, packed = [], array("f")
        for index, row in enumerate(items):
            vector = row.pop("vector", None)
            if vector is None:
                continue
            if self.dimension == 0 or len(vector) != self.dimension:
                raise MemoryDBError(f"row {index} must have a nonzero vector dimension of {self.dimension}")
            if len(packed) + self.dimension > 32 * 1024 * 1024:
                raise MemoryDBError("packed vectors exceed 128 MiB, split into smaller batches")
            indices.append(index)
            if isinstance(vector, (list, tuple)):
                packed.extend(vector)
                continue
            try:
                view = memoryview(vector)
            except TypeError:
                view = None
            if view is not None and view.ndim != 1:
                raise MemoryDBError("each vector must be one-dimensional")
            if (view is not None and view.format == "f" and view.itemsize == 4 and view.c_contiguous):
                packed.frombytes(view.cast("B"))
            else:
                # array.extend(array(...)) rejects a different type code.
                # Iterating also converts strided float64 views to native f32.
                packed.extend(iter(vector))
            if len(packed) != len(indices) * self.dimension:
                raise MemoryDBError(f"row {index} yielded an inconsistent vector length")
        if not indices:
            return {}
        return {"_binary": packed, "vector_rows": indices}

    def apply(self, *, upsert: Iterable[Mapping] = (), delete: Iterable[str] = ()) -> int:
        """Atomically apply one batch. An ID may appear only once."""
        if isinstance(delete, str):
            raise TypeError("delete must be an iterable of IDs, for example ['m1']")
        rows = self._prepare(upsert, query=False, binary=True)
        return self._call("apply", batch={"upsert": rows, "delete": list(delete)}, **self._pack(rows))

    def ingest(self, records: Iterable[Mapping], *, batch_size: int = 1024) -> dict:
        """Stream upserts with bounded buffering. Each completed batch commits separately."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        source = iter(records)
        count = batches = 0
        version = self.stats()["version"]
        while chunk := list(islice(source, batch_size)):
            version = self.apply(upsert=chunk)
            count += len(chunk)
            batches += 1
        return {"records": count, "batches": batches, "version": version}

    def upsert(self, memory: Mapping) -> int:
        return self.apply(upsert=[memory])

    def delete(self, id: str) -> int:
        return self._call("delete", id=id)

    def get(self, id: str) -> dict | None:
        return self._call("get", id=id)

    def search(self, text: str = "", **options) -> dict:
        """Search using any combination of text, vector, clues, links, time and filters."""
        request = self._prepare([{"text": text, **options}], query=True, binary=True)[0]
        vector = request.pop("vector", None)
        return self._call("search", query=request, _binary=vector)

    def search_many(self, queries: Iterable[Mapping]) -> list[dict]:
        """Score a group of queries against one consistent index version."""
        rows = self._prepare(queries, query=True, binary=True)
        return self._call("search_many", queries=rows, **self._pack(rows))

    def stats(self) -> dict:
        return self._call("stats")

    def vector_mean(self) -> list[float] | None:
        """Return the mean of the live unit vectors, or None for no vectors."""
        return self._call("vector_mean")

    def compact(self) -> None:
        self._call("compact")

    def checkpoint(self) -> None:
        self._call("checkpoint")
