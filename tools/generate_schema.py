"""Regenerate the standalone JSON Schemas shipped with the public API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "docs" / "schemas"
DRAFT = "https://json-schema.org/draft/2020-12/schema"


def integer(lo=0, hi=None):
    value = {"type": "integer", "minimum": lo}
    if hi is not None:
        value["maximum"] = hi
    return value


def num(lo=0, hi=None):
    value = {"type": "number", "minimum": lo}
    if hi is not None:
        value["maximum"] = hi
    return value


def obj(fields, required=None, *, optional=()):
    schema = {"type": "object", "properties": fields, "additionalProperties": False}
    required = [k for k in fields if k not in optional] if required is None else required
    if required:
        schema["required"] = list(required)
    return schema


def array(items, **limits):
    return {"type": "array", "items": items, **limits}


def ref(key):
    return {"$ref": "#/$defs/" + key}


def maybe(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def fields(names, value):
    return dict.fromkeys(names.split(), value)


def schemas():
    string = {"type": "string"}
    boolean = {"type": "boolean"}
    key = {"type": "string", "minLength": 1, "maxLength": 4096, "pattern": r"^(?![\s\S]*\u0000)[\s\S]*\S"}
    labels = array(ref("key"), maxItems=1024)
    attrs = {"type": "object", "propertyNames": ref("key"), "maxProperties": 1024,
             "additionalProperties": {"type": "string", "maxLength": 4096, "pattern": r"^[^\u0000]*$"}}
    clock = integer(-(2**63), 2**63-1)
    vector = maybe(array({"type": "number"}, minItems=1, maxItems=16384))
    base = {"key": key, "labels": labels, "timestamp": clock, "attrs": attrs}
    signals = "semantic lexical clues links time importance"
    metadata = {"id": ref("key"), "timestamp": ref("timestamp"), "text": string,
                **fields("clues tags links", ref("labels")), "attrs": ref("attrs")}
    record = obj({**metadata, "vector": vector, "importance": num(0, 1)}, ["id"])
    interval = obj(fields("gte lt", ref("timestamp")), [])
    interval["minProperties"] = 1
    hard = obj({**fields("ids exclude_ids all_clues any_clues exclude_clues all_tags any_tags "
                         "exclude_tags contains", ref("labels")),
                **fields("clue_groups tag_groups", array({**ref("labels"), "minItems": 1}, maxItems=1024)),
                "exclude_attrs": {"type": "object", "propertyNames": ref("key"), "maxProperties": 1024,
                                  "additionalProperties": array(attrs["additionalProperties"], maxItems=1024)},
                "ranges": {"type": "object", "propertyNames": ref("key"), "maxProperties": 1024,
                           "additionalProperties": interval},
                **fields("from until", maybe(ref("timestamp"))), "attrs": ref("attrs")}, [])
    examples = array(ref("key"), maxItems=64, uniqueItems=True)
    feedback = obj({**fields("positive negative", examples),
                    **fields("positive_weight negative_weight", num(0, 8)),
                    **fields("infer_clues exclude_examples", boolean)}, [])
    feedback["anyOf"] = [{"required": [k], "properties": {k: {"minItems": 1}}}
                         for k in ("positive", "negative")]
    query = obj({"text": {"type": "string", "maxLength": 16384}, "vector": vector,
                 **fields("clues related_to", ref("labels")), "feedback": maybe(feedback),
                 "filter": hard, "near": maybe(obj({"at": ref("timestamp"),
                                                    "half_life": {"type": "number", "exclusiveMinimum": 0}})),
                 "weights": obj(fields(signals, num(0, 1_000_000)), []),
                 "fusion": {"enum": ["adaptive", "linear"]}, "mode": {"enum": ["auto", "fast", "exact"]},
                 "limit": integer(1, 10000), "offset": integer(0, 9999), "min_score": num(0, 1),
                 "ef": integer(0, 65536), "candidates": integer(1, 65536),
                 **fields("expand explain include_text", boolean)}, [])
    evidence = obj({"direct_match": boolean, "semantic": maybe(num(-1, 1)),
                    **fields("lexical lexical_used identifier_coverage event_coverage clue_coverage link_coverage time "
                             "importance agreement_bonus expansion_bonus", num(0, 1)),
                    **fields("matched_clues matched_links", ref("labels")), "via": maybe(ref("key"))})
    hit = obj({**metadata, "score": num(0, 1), "evidence": ref("evidence")}, optional=("text", "evidence"))
    archive_hit = obj({**hit["properties"], "shard": string}, optional=("text", "evidence"))
    stats = {**fields("version live scored eligible_scored expanded ef_used candidate_budget", integer()),
             "plan": string, "exhaustive": boolean, "elapsed_us": num(),
             "active_weights": obj(fields(signals, num(0, 5_000_000))),
             "feedback": obj({**fields("positive_vectors negative_vectors", integer()),
                              "inferred_clues": ref("labels")})}
    local = obj(stats, optional=("feedback",))
    shard = obj({**stats, **fields("cached snapshot_loaded", boolean), "open_us": num()}, optional=("feedback",))
    archive = obj({**fields("shards_total shards_searched pruned_by_name pruned_by_time pruned_by_attrs "
                            "pruned_by_labels attrs_fallback labels_fallback pruned_by_rank cold_opens "
                            "cache_hits scored eligible_scored expanded", integer()),
                   **fields("encode_us open_us engine_us elapsed_us", num()),
                   **fields("route_cached exhaustive", boolean), "plan": {"enum": ["archive", "archive_time"]},
                   "shards": {"type": "object", "additionalProperties": ref("shard_stats")}})
    result = {"oneOf": [obj({"hits": array(ref("hit")), "stats": ref("local_stats")}),
                        obj({"hits": array(ref("archive_hit")), "stats": ref("archive_stats")})]}
    result_defs = {**base, "evidence": evidence, "hit": hit, "archive_hit": archive_hit,
                   "local_stats": local, "shard_stats": shard, "archive_stats": archive}
    source = obj({**fields("id kind name extension", string), "path": maybe(string), "bytes": integer(),
                  "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"}})
    locator = obj({**fields("type origin member color sheet caption_origin chapter_file", string), "scene_cut": boolean,
                   **fields("part frame start_ms end_ms char_start char_end subtitle_track", integer()),
                   **fields("width height line last_line paragraph page slide row cue caption_count chapter", integer(1))},
                  ["type", "part", "origin"])
    strength = {"rank": integer(1), "score": num(0, 1), "strength": num(0, 1),
                "features": ref("evidence")}
    span = {"start": integer(), "end": integer(1)}
    association = obj({"via": ref("key"), "via_source": ref("key"), "via_name": string,
                       "channel": {"enum": ["visual", "cross"]},
                       "seed_similarity": num(-1, 1), "semantic": maybe(num(-1, 1)), "strength": num(0, 1),
                       "seed_score": num(0, 1), "base_score": num(0, 1), "boost": num(0, 1),
                       **fields("shared_clues shared_tags", ref("labels")), **span,
                       "delta_seconds": integer(1-2**64, 2**64-1), "within_window": boolean})
    contributions = obj({"text": obj({**strength, "exact_phrase": boolean}), "visual": obj(strength),
                         "cross": obj({**strength, **span}), "association": association}, [])
    contributions["minProperties"] = 1
    media_hit = obj({**metadata, "score": num(0, 1), "source": source, "location": locator,
                     "evidence": contributions}, optional=("evidence", "text"))
    channels = obj(fields("text visual cross shared_clues shared_tags nearby other_sources", ref("local_stats")), [])
    media_stats = obj({"plan": {"enum": ["fusion", "visual", "text", "cross", "association"]}, "pool": integer(1, 10000),
                       **fields("candidate_pool_full grouped exhaustive", boolean),
                       "channels": {**channels, "minProperties": 1},
                       "batch_size": integer(1, 16), "cache_hit": boolean, "can_upgrade": boolean,
                       "visual_seed_only": boolean,
                       "associated": integer(), **fields("encode_us engine_us elapsed_us cross_shift", num())},
                      optional=("batch_size", "cache_hit", "associated", "can_upgrade", "cross_shift",
                                "visual_seed_only"))
    media_result = obj({"hits": array(media_hit), "stats": media_stats})
    media_query = obj({**{k: v for k, v in query["properties"].items() if k != "vector"},
                       **fields("image kind extension source_id", string), "visual_vector": vector,
                       "channel": {"enum": ["auto", "visual", "text", "cross"]}, "group_by_source": boolean,
                       "associate": boolean, "association_window": integer(1, 2**63-1), "calibrate_cross": boolean,
                       "pool": integer(1, 10000), **fields("start_ms until_ms", integer())}, [])
    packed_image = {"required": ["visual_vector"], "properties": {"visual_vector": {"type": "array"}}}
    has_image = {"anyOf": [{"required": ["image"]}, packed_image]}
    related = {"anyOf": [{"required": ["association_window"]},
                         {"required": ["associate"], "properties": {"associate": {"const": True}}}]}
    media_query["allOf"] = [
        {"if": packed_image, "then": {"not": {"required": ["image"]},
                                     "properties": {"text": {"pattern": r"^\s*$"}}}},
        {"if": {"required": ["channel"], "properties": {"channel": {"const": "cross"}}}, "then": has_image},
        {"if": related, "then": {**has_image, "properties": {"channel": {"not": {"const": "visual"}}}}},
    ]
    for name, schema, defs in (("memory", record, base), ("query", query, base),
                               ("search-result", result, result_defs), ("media-query", media_query, base),
                               ("media-result", media_result, {**base, "evidence": evidence, "local_stats": local})):
        yield name, {"$schema": DRAFT, "title": "MemoryBatter " + name, **schema, "$defs": defs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if committed schemas are stale")
    args = parser.parse_args()
    if not args.check:
        SCHEMAS.mkdir(parents=True, exist_ok=True)
    for name, schema in schemas():
        text = json.dumps(schema, ensure_ascii=False, indent=2) + "\n"
        path = SCHEMAS / (name + ".schema.json")
        if args.check:
            if path.read_text("utf-8") != text:
                raise SystemExit(f"Out of date: {path}")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
