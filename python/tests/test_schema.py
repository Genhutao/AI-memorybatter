"""These examples execute against the real native ABI before checking the schema."""
import json
from pathlib import Path

import pytest

from memorybatter import Archive, MediaDB, MemoryDB

jsonschema = pytest.importorskip("jsonschema")
ROOT = Path(__file__).resolve().parents[2]


def schema(name):
    doc = json.loads((ROOT / "docs" / "schemas" / f"{name}.schema.json").read_bytes())
    jsonschema.Draft202012Validator.check_schema(doc)
    return jsonschema.Draft202012Validator(doc)


def test_jsonl_examples_match_record_query_and_response_schemas(tmp_path):
    memory, query, result = (schema(k) for k in ("memory", "query", "search-result"))
    commands = [json.loads(line) for line in (ROOT / "examples" / "demo.jsonl").read_bytes().splitlines()]
    records = commands[0]["batch"]["upsert"]
    questions = [item["query"] for item in commands if item["op"] == "search"]
    questions += [dict(), {"include_text": False, "explain": False},
                  {"filter": {"from": -(2**63), "until": 2**63-1}, "near": {"at": -1, "half_life": .2}}]
    with MemoryDB(dimension=3) as db:
        for row in records:
            memory.validate(row)
        db.apply(upsert=records)
        for q, output in zip(questions, db.search_many(questions), strict=True):
            query.validate(q)
            result.validate(output)
        memory.validate(db.get("m1"))
    with Archive(tmp_path, dimension=3) as archive:
        result.validate(archive.search())
        archive.add_shard("archive", records)
        for q in questions:
            result.validate(archive.search(**q, shards="archive"))


def test_schema_refuses_malformed_structures():
    memory, query, result = (schema(k) for k in ("memory", "query", "search-result"))
    for bad in ({"text": "没有 id"}, {"id": " \n"}, {"id": "hidden\0id"}, {"id": "x", "unknown": 2}):
        assert not memory.is_valid(bad)
    for bad in ({"filter": {"tag": ["a"]}}, {"limit": 0}, {"feedback": {}},
                {"near": {"at": 5, "half_life": -1}}, {"vector": []}):
        assert not query.is_valid(bad)
    assert not result.is_valid({"hits": [{"score": 2}], "stats": {}})


def test_media_query_and_response_schema(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    query, response = schema("media-query"), schema("media-result")
    path = tmp_path / "blue.png"
    Image.new("RGB", (30, 22), "blue").save(path)
    with MediaDB(cache_bytes=1 << 20) as db:
        db.index_file(path)
        response.validate(db.search_vectors([db.image_vector(path)])[0])
        for options in ({"text": "蓝色", "filter": {"ranges": {"mb.width": {"gte": 30}}}},
                        {"image": str(path)}, {"channel": "visual", "text": "蓝色"},
                        {"include_text": False, "explain": False}, {"kind": "video", "start_ms": 3}):
            query.validate(options)
            response.validate(db.search(**options))
            repeated = db.search(**options)
            assert repeated["stats"]["cache_hit"]
            response.validate(repeated)
        assert not query.is_valid({"filter": {"ranges": {"mb.width": {}}}})
        assert not query.is_valid({"kind": "image", "vector": [1, 2]})
        query.validate({"channel": "cross", "image": str(path), "association_window": 600,
                        "calibrate_cross": False, "associate": True,
                        "filter": {"exclude_attrs": {"mb.source": ["private"]},
                                   "clue_groups": [["A", "B"], ["C"]], "tag_groups": [["X"]]}})
        assert not query.is_valid({"filter": {"clue_groups": [[]]}})
        assert not query.is_valid({"filter": {"tag_groups": ["X"]}})
        query.validate({"visual_vector": [1, 2], "associate": True})
        query.validate({"associate": False, "text": "列车"})
        for bad in ({"association_window": 0}, {"association_window": 2**63}, {"associate": 1},
                    {"image": "p.jpg", "channel": "visual", "associate": True}, {"channel": "cross"},
                    {"text": "query", "association_window": 3}, {"image": "p.jpg", "visual_vector": [1, 2]},
                    {"text": "query", "visual_vector": [1, 2]},
                    {"calibrate_cross": "off"}, {"filter": {"exclude_attrs": {"mb.source": "x"}}}):
            assert not query.is_valid(bad)
