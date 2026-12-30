"""These examples execute against the real native ABI before checking the schema."""
import json
from pathlib import Path

import pytest

from memorybatter import Archive, MemoryDB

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
