"""Conservative, versioned shard membership filters for exact label predicates.

All normalization and CRC32 fingerprints come from the Rust index itself. We
only reject definite non-members. Positives still pass through the full engine.
"""
from __future__ import annotations

from zlib import crc32

from .client import MemoryDB


FIELDS = ("all_clues", "any_clues", "all_tags", "any_tags")
_MIN_SHIFT = 5    # 32 bytes per small dictionary
_MAX_SHIFT = 14   # at most 16 KiB per dictionary


def _positions(value: int, mask: int):
    # Double hashing. An odd step visits every bit in a power-of-two table.
    step = ((value >> 16) ^ (value << 7)) | 1
    for i in range(4):
        yield (value + i * step) & mask


def _encode(values):
    if values is None:
        return 0, b""
    shift = min(_MAX_SHIFT, max(_MIN_SHIFT, (max(1, len(values) * 2) - 1).bit_length()))
    bits = bytearray(1 << shift)
    mask = len(bits) * 8 - 1
    for value in values:
        for pos in _positions(value, mask):
            bits[pos >> 3] |= 1 << (pos & 7)
    return shift, bytes(bits)


def encode_summaries(native: MemoryDB) -> bytes:
    """The engine reports None when enumerating a dictionary would exceed its cap."""
    clues, tags = native._call("label_hashes")
    left, a = _encode(clues)
    right, b = _encode(tags)
    return bytes((1, left, right)) + a + b


def label_key(filters):
    """Copy only the four positive predicates. Soft evidence must never prune."""
    key = []
    for field in FIELDS:
        labels = filters.get(field, ())
        if not isinstance(labels, (tuple, list)) or len(labels) > 1024:
            return ()  # Leave invalid input to the full request validator.
        if any(type(s) is not str for s in labels):
            return ()
        key.append(tuple(labels))
    return tuple(key) if any(key) else ()


def probes(key):
    """Normalize once per route miss using the same NFKC and case rules as insertion."""
    labels = [s for group in key for s in group]
    with MemoryDB() as native:
        fingerprints = iter(native._call("hash_labels", labels=labels))
    return tuple(tuple(next(fingerprints) for _ in group) for group in key)


def may_match(payload, checksum, hashes):
    """False excludes a shard. None falls back for missing, unknown or damaged metadata."""
    if (not isinstance(payload, bytes) or not 3 <= len(payload) <= 3 + (2 << _MAX_SHIFT)
            or payload[0] != 1 or crc32(payload) != checksum):
        return None
    left, right = payload[1], payload[2]
    if any(s != 0 and not _MIN_SHIFT <= s <= _MAX_SHIFT for s in (left, right)):
        return None
    middle = 3 + ((1 << left) if left else 0)
    if len(payload) != middle + ((1 << right) if right else 0):
        return None
    known = True
    view = memoryview(payload)
    for i, bits in enumerate((view[3:middle], view[middle:])):
        required, alternatives = hashes[2 * i:2 * i + 2]
        if not required and not alternatives:
            continue
        if not bits:
            known = False
            continue
        mask = len(bits) * 8 - 1

        def possible(value):
            return all(bits[pos >> 3] & (1 << (pos & 7)) for pos in _positions(value, mask))

        if not all(map(possible, required)) or (alternatives and not any(map(possible, alternatives))):
            return False
    return True if known else None
