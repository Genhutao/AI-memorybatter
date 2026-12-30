from concurrent.futures import ThreadPoolExecutor
import json
import math

import pytest

from memorybatter import MemoryDB, MemoryDBError, calibrate


def test_flat_mixed_search_is_exhaustive_with_deletes_and_compaction(tmp_path):
    root = tmp_path / "flat"
    q = dict(text="汉语", vector=[1, .5], filter={"any_tags": ["tag"]}, limit=15)
    with MemoryDB(root, dimension=2, graph="flat") as db:
        db.ingest({"id": str(i), "timestamp": i, "vector": [1, (i % 350) / 350],
                   "tags": ["tag"], "text": "汉语" if i % 11 == 0 else ""} for i in range(9100))
        assert db.stats()["graph"] == {"m": 0, "ef_construction": 0}
        ties = db.search(vector=[1, .5])
        assert ties["stats"]["plan"] == "vector_tie_exact"
        assert ties["stats"]["exhaustive"] and ties["hits"][0]["id"] == "8925"
        db.delete("175")
        for compact in (False, True):
            if compact:
                db.compact()
            found = db.search(**q)
            assert found["stats"]["exhaustive"] and found["stats"]["ef_used"] == 0
            assert db.search(**q, mode="exact")["hits"] == found["hits"]
        db.checkpoint()
    with MemoryDB(root, dimension=2, graph="flat") as db:
        assert db.stats()["snapshot_loaded"] and db.search(**q)["hits"] == found["hits"]
    with pytest.raises(MemoryDBError, match="graph"):
        MemoryDB(dimension=3, graph="typo")


def test_sparse_binary_matrix_and_streaming_reopen(tmp_path):
    from array import array
    import struct
    dimension = 512
    x = array("f", [1] + [0] * (dimension - 1))
    y = array("f", [0, 1] + [0] * (dimension - 2))
    rows = [
        {"id": "x", "vector": memoryview(x)},
        {"id": "none", "text": "只含文本"},
        {"id": "y", "vector": array("d", y)},
    ]
    with MemoryDB(tmp_path / "stream", dimension=dimension) as db:
        assert db.apply(upsert=rows) == 1
        assert rows[0]["vector"].obj is x
        queries = [{"vector": x}, {"text": "文本"}, {"vector": y, "limit": 1}]
        hits = db.search_many(iter(queries))
        assert [r["hits"][0]["id"] for r in hits] == ["x", "none", "y"]
        assert all(r["stats"]["version"] == 1 for r in hits)
        assert [r["hits"] for r in hits] == [db.search(**q)["hits"] for q in queries]
        stream = ({"id": str(i), "vector": x} for i in range(70))
        # More than 16,384 floats in one batch is legal, even though a
        # single embedding is capped at 16,384 dimensions.
        assert db.ingest(stream, batch_size=48) == {"records": 70, "batches": 2, "version": 3}
        assert db.ingest([]) == {"records": 0, "batches": 0, "version": 3}
        assert db.stats()["vectors"] == 72
        assert db.search_many([]) == []
        db.checkpoint()
    with MemoryDB(tmp_path / "stream", dimension=dimension) as db:
        assert db.stats()["live"] == 73
        assert db.get("none")["vector"] is None
        assert struct.pack("512f", *db.get("y")["vector"]) == y.tobytes()


def test_packed_and_json_batches_agree_and_fail_atomically():
    from array import array
    records = [{"id": str(i), "text": f"测试 {i}", "vector": [i + .1, 1, -i * .7]}
               for i in range(32)]
    with MemoryDB(dimension=3) as packed, MemoryDB(dimension=3) as plain:
        packed.apply(upsert=records)
        plain._call("apply", batch={"upsert": records})
        assert [packed.get(str(i)) for i in range(32)] == [plain.get(str(i)) for i in range(32)]
        vectors = [{"vector": [i + .3, -.5, 1], "text": "测试"} for i in range(12)]
        expected = plain._call("search_many", queries=vectors)
        assert [r["hits"] for r in packed.search_many(vectors)] == [r["hits"] for r in expected]
        for bad in ([1, 0], [1, 0, math.nan], [1, math.inf, 2], [0, 0, 0]):
            with pytest.raises(MemoryDBError):
                packed.apply(upsert=[{"id": "ok"}, {"id": "bad", "vector": bad}], delete=["0"])
            assert packed.stats()["version"] == 1
            assert packed.get("0") and packed.get("ok") is None
        for indices in ([0, 0], [1, 0], [0, 2]):
            with pytest.raises(MemoryDBError):
                packed._call("apply", batch={"upsert": [{"id": "a"}, {"id": "b"}]},
                             vector_rows=indices, _binary=array("f", [1, 0, 0] * 2))
        with pytest.raises(MemoryDBError):
            packed._call("apply", batch={"upsert": records}, vector_rows=[0],
                         _binary=array("f", [1, 0, 0]))
        with pytest.raises(MemoryDBError):
            packed._call("search_many", queries=[{}], vector_rows=[0])
        assert packed.stats()["version"] == 1


def test_ingest_has_bounded_reads_and_per_batch_commit():
    with MemoryDB() as db:
        def stream():
            for i in range(4):
                if i == 2:
                    assert db.stats()["live"] == 2
                yield {"id": str(i) if i < 3 else "2"}
        with pytest.raises(MemoryDBError, match="repeated ID"):
            db.ingest(stream(), batch_size=2)
        assert db.stats()["live"] == 2
        assert db.get("2") is None
        for bad in (0, -1, False, 1.2):
            with pytest.raises(ValueError):
                db.ingest([], batch_size=bad)


def test_binary_vectors_and_local_calibration():
    from array import array
    with MemoryDB(dimension=2) as db:
        db.apply(upsert=[dict(id="a", vector=[1, 0]), dict(id="b", vector=[0, 1])])
        for vector in ([1, 0], (1, 0), array("d", [1, 0]), memoryview(array("f", [1, 0]))):
            assert db.search(vector=vector)["hits"][0]["id"] == "a"
        version = db.stats()["version"]
        report = calibrate(db, [{"vector": [1, 0]}, {"vector": [0, 1]}], k=1, rounds=2)
        assert report["version"] == version == db.stats()["version"]
        assert len(report["profiles"]) == 8
        assert all(p["recall_at_k"] == 1.0 for p in report["profiles"])
        assert db.search(vector=[1, 0], **report["recommended"])["hits"][0]["id"] == "a"
        with pytest.raises(ValueError, match="none"):
            calibrate(db, [{"clues": ["absent"]}])
        with pytest.raises(ValueError, match="controls"):
            calibrate(db, [{"limit": 4}])


def test_graph_config():
    with MemoryDB(dimension=3, graph={"m": 12, "ef_construction": 80}) as db:
        assert db.stats()["graph"] == {"m": 12, "ef_construction": 80}
    with pytest.raises(MemoryDBError):
        MemoryDB(dimension=3, graph={"m": 200})


def test_python_interface(tmp_path):
    with MemoryDB(tmp_path / "本地库", dimension=2) as db:
        assert db.apply(upsert=[
            dict(id="x", text="小张约我下周开会", clues=["小张", "青鸟"], vector=[0.1, 0.2],
                 attrs={"部门": "设计"}, timestamp=12),
            dict(id="y", text="小王下周请假", vector=[0.5, 0.6], timestamp=15)
        ]) == 1
        q = dict(text="开会", clues=["小张"], filter={"attrs": {"部门": "设计"}},
                 vector=[0.3, 0.6], near={"at": 10, "half_life": 10.0})
        r = db.search(**q)
        assert r["stats"]["exhaustive"]
        assert [hit["id"] for hit in r["hits"]] == ["x"]
        assert r["hits"][0]["evidence"]["semantic"] == pytest.approx(1.0)
        assert db.search_many([q])[0]["hits"] == r["hits"]
        assert db.search(filter={"from": 12, "until": 15})["hits"][0]["id"] == "x"
        assert db.stats()["live"] == 2
        assert db.get("unknown") is None
        db.checkpoint()
        assert db.delete("x") == 2
        with pytest.raises(MemoryDBError):
            MemoryDB(tmp_path / "本地库", dimension=2)
    with pytest.raises(MemoryDBError):
        db.search()
    with MemoryDB(tmp_path / "本地库", dimension=2) as db:
        assert db.stats()["snapshot_loaded"]
        assert db.get("x") is None
        db.compact()
        assert db.stats()["rows"] == 1


def test_rejections_and_consistency():
    with MemoryDB(dimension=2) as db:
        with pytest.raises(MemoryDBError):
            db.apply(upsert=[{"id": "a"}, {"id": "bad", "vector": [0, 0]}])
        assert db.stats()["live"] == 0
        for kwargs in ({"limit": 0}, {"vector": [0, 0]}, {"vector": [1]},
                       {"vector": [math.nan, 1]}, {"filter": {"unknown": []}}):
            with pytest.raises(MemoryDBError):
                db.search(**kwargs)
        db.upsert({"id": "a", "text": "检索", "vector": [1, 0]})
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda _: db.search("检索"), range(64)))
        assert all(item["hits"][0]["id"] == "a" for item in results)
        assert json.dumps(results)


def test_automatic_embedding_without_changing_inputs():
    class FakeEncoder:
        dimension = 2

        def encode(self, texts, *, query=False):
            return [[1.0, 0.0] if "苹果" in text or query else [0.0, 1.0] for text in texts]

    with MemoryDB(encoder=FakeEncoder()) as db:
        rows = [dict(id="a", text="苹果"), dict(id="b", text="香蕉")]
        db.apply(upsert=rows)
        assert "vector" not in rows[0]
        assert db.search("红色水果")["hits"][0]["id"] == "a"
        result = db.search("水果", vector=[0, 1], explain=False, include_text=False)["hits"][0]
        assert result["id"] == "b"
        assert "text" not in result and "evidence" not in result
