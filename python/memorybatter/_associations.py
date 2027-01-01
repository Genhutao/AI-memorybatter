# SPDX-License-Identifier: GPL-3.0-only
"""One-hop associations from a strong direct image match to other files or notes."""
from __future__ import annotations

from ._cross import CrossIndex, excluding_source


def _anchor(responses, window):
    # A matching local photo is a stronger context than a plausible caption.
    time_only = None
    for name, floor in (("visual", 0.80), ("cross", 0.34)):
        if name not in responses:
            continue
        available = []
        for row in responses[name]["hits"][:3]:
            similarity = row["evidence"].get("semantic")
            # A shift used to balance fusion scales is not extra evidence
            # for promoting a weak match into a new association.
            if similarity is not None and similarity >= floor:
                available.append((row, similarity))
        if available:
            # Prefer explicit context over time alone, but never let weakly
            # related metadata displace a much better semantic match.
            best = max(value for _, value in available)
            for row, similarity in available:
                if similarity >= best - 0.04 and (row["clues"] or row["tags"]):
                    return name, row, similarity
            if window and time_only is None:
                time_only = (name, *available[0])
    return time_only


def _paths(anchor, original, window):
    # Keep the caller's alternatives and require anchor overlap independently.
    # Post-filtering alone can discard every row in a crowded top-k.
    for field in ("clues", "tags"):
        if anchor[field]:
            hard = dict(original)
            if not hard.get("any_" + field):
                hard["any_" + field] = anchor[field]
            else:
                key = field.removesuffix("s") + "_groups"
                groups = hard.get(key, ())
                if sum(map(len, groups)) + len(anchor[field]) <= 1024:
                    hard[key] = [*groups, anchor[field]]
            yield "shared_" + field, hard
    if window:
        at = anchor["timestamp"]
        hard = dict(original)
        hard["from"] = max(-(2**63), at - window)
        if original.get("from") is not None:
            hard["from"] = max(hard["from"], original["from"])
        # until is exclusive. At i64::MAX, omit the upper bound instead of
        # overflowing or losing a valid match at the last representable second.
        if at + window < 2**63 - 1:
            hard["until"] = at + window + 1
            if original.get("until") is not None:
                hard["until"] = min(hard["until"], original["until"])
        yield "nearby", hard


def expand(index, responses, vector, constraints, width, window, options, include_text):
    """Return bounded extra candidates, their derivation, and each native plan."""
    selected = _anchor(responses, window)
    if selected is None:
        return {}, {}
    name, anchor, similarity = selected
    origin = anchor["attrs"]["mb.source"]
    if "mb.source" in constraints.get("attrs", {}):
        # User explicitly limited the query to one file.
        return {}, {}
    # A single large source may otherwise consume the entire candidate list.
    # Keep caller exclusions intact, even at the native limit.
    constraints = excluding_source(constraints, origin) or constraints
    clues, tags = set(anchor["clues"]), set(anchor["tags"])
    found, stats = {}, {}
    limit = min(128, max(24, width * 2))
    for path, hard in _paths(anchor, constraints, window):
        # Score new rows on exactly the direct query's scale, including
        # user-supplied soft signals. Proximity is rewarded separately below.
        params = dict(options, filter=hard, limit=limit, explain=True, include_text=include_text)
        response = index.search(vector=vector, **params)
        stats[path] = response["stats"]
        for row in CrossIndex.collapse(response)["hits"]:
            key = row["id"]
            if row["attrs"]["mb.source"] == origin or key in found:
                continue
            shared = sorted(clues.intersection(row["clues"]))
            labels = sorted(tags.intersection(row["tags"]))
            delta = row["timestamp"] - anchor["timestamp"]
            near = window is not None and abs(delta) <= window
            if not shared and not labels and not near:
                continue
            # Time alone is deliberately weak, even for identical timestamps.
            # Distinct clues outweigh generic tags. Only direct hits can seed.
            proximity = (1 - abs(delta) / window) if near else 0
            semantic = row["evidence"].get("semantic")
            support = max(0, min(1, ((semantic or 0) - 0.20) / 0.24))
            value = (0.18 + 0.34 * bool(shared) + 0.15 * bool(labels)
                     + 0.12 * proximity + 0.10 * support)
            confidence = min(1, similarity / (0.95 if name == "visual" else 0.42))
            start, end = row["_span"]
            proof = {"via": anchor["id"], "via_source": origin, "via_name": anchor["attrs"]["mb.name"],
                     "channel": name, "seed_score": anchor["score"],
                     "seed_similarity": similarity, "shared_clues": shared, "shared_tags": labels,
                     "delta_seconds": delta, "within_window": near, "semantic": semantic,
                     "start": start, "end": end, "strength": min(0.84, value * confidence)}
            found[key] = row, proof
    return found, stats
