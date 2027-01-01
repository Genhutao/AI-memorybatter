from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import sqlite3
import subprocess
import sys

import pytest

from memorybatter.archive import Archive
from memorybatter.client import MemoryDB, MemoryDBError


def test_indexed_latest_lookup_keeps_global_ties_and_pages(tmp_path):
    with Archive(tmp_path, graph="flat", max_open=2) as db:
        for name in ["z", "b", "c", "a", "甲", "d", "beta"]:
            db.add_shard(name, [{"id": "1", "timestamp": 100}, {"id": "2", "timestamp": 100},
                                {"id": "3", "timestamp": 99, "tags": [name]}], checkpoint=False)
        all_hits = db.search(limit=30, shards=[r["name"] for r in db.shards()])["hits"]
        for k in [1, 2, 5, 10]:
            for offset in [0, 1, 6, 14, 21]:
                found = db.search(limit=k, offset=offset)
                assert found["hits"] == all_hits[offset:offset+k]
                stats = found["stats"]
                assert stats["shards_searched"] <= min(k + offset, 7)
                assert stats["pruned_by_rank"] + stats["shards_searched"] == 7
                assert stats["pruned_by_time"] == 0
        assert db.search(limit=1, filter={"all_tags": ["z"]})["hits"][0]["shard"] == "z"
        assert db.search(limit=1, near={"at": 99, "half_life": 1})["hits"][0]["timestamp"] == 99


def test_membership_summary_never_discards_present_labels():
    from memorybatter import _routing
    from zlib import crc32
    rng = Random(91)
    for n in [1, 50, 700, 5000, 16000]:
        keys = [rng.randrange(2**32) for _ in range(n)]
        shift, data = _routing._encode(keys)
        payload = bytes((1, shift, 0)) + data
        digest = crc32(payload)
        probes = ((keys,), ((),))
        assert _routing.may_match(payload, digest, probes) is True
        assert _routing.may_match(payload, digest, ((keys,), ((1,),))) is None
        assert _routing.may_match(payload, digest ^ 1, probes) is None
        assert _routing.may_match(payload[:-1], crc32(payload[:-1]), probes) is None


def test_label_routes_prune_by_canonical_clues_and_tags_without_weakening_filters(tmp_path):
    with Archive(tmp_path, max_open=1) as db:
        for name, clue, tag in (("a", "Ｃ++", "上线"), ("b", "C#", "上线"), ("c", "Ｃ++", "取消")):
            db.add_shard(name, [{"id": name, "timestamp": 10, "clues": [clue, "共同  项目"],
                                 "tags": [tag, "Ｔｅａｍ"]}])
        hard = {"all_clues": ["c++", "共同 项目"], "any_tags": ["未知", "上线"], "all_tags": ["team"]}
        result = db.search(filter=hard)
        assert [h["id"] for h in result["hits"]] == ["a"]
        assert result["stats"]["pruned_by_labels"] == 2 and result["stats"]["cold_opens"] == 1
        assert db.search(filter=hard)["stats"]["route_cached"]
        hard["all_clues"][0] = "c#"
        assert db.search(filter=hard)["hits"][0]["id"] == "b"
        hit = db.search(filter={"any_clues": ["c++", "不存在"], "exclude_tags": ["取消"]})
        assert [h["id"] for h in hit["hits"]] == ["a"]
        assert hit["stats"]["pruned_by_labels"] == 1
        grouped = {"clue_groups": [["c++", "未录入"], ["共同 项目"]],
                   "tag_groups": [["team"], ["上线", "发布"]]}
        result = db.search(filter=grouped)
        assert result["stats"]["pruned_by_labels"] == 2
        assert [h["id"] for h in result["hits"]] == ["a"]
        assert db.search(filter=grouped)["stats"]["route_cached"]
        grouped["tag_groups"][1][0] = "取消"
        assert [h["id"] for h in db.search(filter=grouped)["hits"]] == ["c"]
        with pytest.raises(MemoryDBError):
            db.search(filter={"clue_groups": [[]]})
        soft = db.search(clues=["不在词典"])
        assert soft["stats"]["shards_searched"] == 3
        assert db.search(filter={"all_tags": ["unknown"]})["stats"]["cold_opens"] == 0
        with pytest.raises(MemoryDBError):
            db.search(filter={"all_tags": ["unknown"], "typo": []})


def test_missing_or_corrupt_label_summaries_fall_back_and_invalidate_cache(tmp_path):
    with Archive(tmp_path) as db:
        for name in ["x", "y", "z"]:
            db.add_shard(name, [{"id": "a", "clues": ["Sigma ΟΣ", "Ｋ－９"], "tags": ["会议"]}])
        query = {"filter": {"all_clues": ["Sigma ΟΣ", "k-9"], "all_tags": ["会议"]}}
        assert len(db.search(**query)["hits"]) == 3
        assert db.search(**query)["stats"]["route_cached"]
        catalog = sqlite3.connect(tmp_path / "archive.sqlite3")
        with catalog:
            catalog.execute("DELETE FROM shard_labels_v1 WHERE storage IN (SELECT storage FROM shards WHERE name='x')")
            catalog.execute("UPDATE shard_labels_v1 SET checksum=-1 WHERE storage IN "
                            "(SELECT storage FROM shards WHERE name='y')")
        catalog.close()
        result = db.search(**query)
        assert not result["stats"]["route_cached"]
        assert result["stats"]["labels_fallback"] == 2 and len(result["hits"]) == 3
        absent = db.search(filter={"all_clues": ["不存在"]})
        assert not absent["hits"] and absent["stats"]["shards_searched"] == 2


def test_label_filters_across_shards_match_independent_per_record_oracle(tmp_path):
    rng = Random(865)
    with Archive(tmp_path, max_open=5) as db:
        all_rows = []
        for i in range(5):
            rows = [{"id": str(j), "timestamp": 200*i+j,
                     "clues": [f"project-{i}", f"person-{rng.randrange(7)}"],
                     "tags": [f"kind-{rng.randrange(4)}", f"team-{i % 2}"]} for j in range(30)]
            db.add_shard(str(i), rows)
            all_rows.extend(rows)
        for _ in range(80):
            f = {"any_clues": [f"person-{rng.randrange(9)}", f"project-{rng.randrange(7)}"],
                 "all_tags": [f"team-{rng.randrange(2)}"], "any_tags": [f"kind-{rng.randrange(6)}"]}
            truth = [r["timestamp"] for r in reversed(all_rows)
                     if set(f["any_clues"]).intersection(r["clues"]) and set(f["all_tags"]) <= set(r["tags"])
                     and set(f["any_tags"]).intersection(r["tags"])]
            result = db.search(filter=f, offset=1, limit=6)
            assert [h["timestamp"] for h in result["hits"]] == truth[1:7]
            f["clue_groups"] = [[f"project-{rng.randrange(5)}", f"person-{rng.randrange(7)}"],
                                [f"project-{rng.randrange(5)}", f"person-{rng.randrange(7)}"]]
            f["tag_groups"] = [[f"kind-{rng.randrange(4)}", f"team-{rng.randrange(2)}"]]
            expected = [r["timestamp"] for r in reversed(all_rows)
                        if r["timestamp"] in truth
                        and all(set(group).intersection(r["clues"]) for group in f["clue_groups"])
                        and all(set(group).intersection(r["tags"]) for group in f["tag_groups"])]
            assert [h["timestamp"] for h in db.search(filter=f, limit=6)["hits"]] == expected[:6]


def test_flat_archive_persists_storage_mode_and_allows_log_only_shards(tmp_path):
    root = tmp_path / "archive"
    with Archive(root, graph="flat", dimension=2) as db:
        rows = [{"id": str(i), "timestamp": i, "text": "交接", "vector": [1, i / 8]}
                for i in range(321)]
        assert db.add_shard("cold", rows, checkpoint=False)["snapshot_bytes"] == 0
        assert db.add_shard("warm", rows)["snapshot_bytes"] > 0
        with pytest.raises(MemoryDBError, match="checkpoint"):
            db.add_shard("invalid", rows, checkpoint=0)
    with Archive(root) as db:
        assert db.stats()["graph"] == "flat"
        preload = db.preload(["cold", "warm"])["shards"]
        assert preload["cold"]["source"] == "wal"
        assert preload["warm"]["source"] == "snapshot"
        hits = db.search(vector=[1, 1], limit=2)["hits"]
        assert [(h["id"], h["shard"]) for h in hits] == [("8", "cold"), ("8", "warm")]
    with pytest.raises(MemoryDBError, match="archive graph"):
        Archive(root, graph="hnsw")
    with pytest.raises(MemoryDBError, match="archive graph"):
        Archive(root, graph="unknown")


def test_archive_identifier_intent_is_shared_across_shards(tmp_path):
    with Archive(tmp_path / "codes", dimension=2) as db:
        db.add_shard("a", [{"id": "x", "text": "AC-123", "timestamp": 0, "vector": [.8, .6]}])
        db.add_shard("b", [{"id": "y", "text": "AC-456", "timestamp": 1, "vector": [1, 0]}])
        opts = dict(vector=[1, 0], mode="exact", expand=False)
        found = db.search("AC-123", **opts)
        assert [hit["id"] for hit in found["hits"]] == ["x", "y"]
        stats = found["stats"]["shards"]
        assert stats["a"]["active_weights"] == stats["b"]["active_weights"]
        assert found["hits"][1]["evidence"]["identifier_coverage"] == 0
        mixed = db.search("AC-123 AC-456 AC-456", **opts)
        assert [hit["evidence"]["identifier_coverage"] for hit in mixed["hits"]] == [.5, .5]
        strict = db.search("AC-123", filter={"contains": ["AC-123"]}, **opts)
        assert [hit["id"] for hit in strict["hits"]] == ["x"]


@pytest.mark.parametrize("weight, expected", [(0, "a"), (1e-50, "a"), (1, "b")])
def test_archive_uses_native_time_weight_when_breaking_ties(tmp_path, weight, expected):
    with Archive(tmp_path / "anchor", dimension=2) as db:
        for shard, timestamp in (("a", 100), ("b", 0)):
            db.add_shard(shard, [{"id": "x", "text": "x", "timestamp": timestamp, "vector": [1, 0]}])
        opts = dict(vector=[1, 0], near={"at": 0, "half_life": 1}, weights={"time": weight})
        assert db.search(**opts)["hits"][0]["shard"] == expected
        assert db.search(**opts, limit=1, offset=1)["hits"][0]["shard"] != expected


def records(start, count=3):
    for i in range(count):
        yield {"id": str(i), "timestamp": start + i, "text": "项目交接",
               "clues": ["设计" if i % 2 else "开发"], "attrs": {"组": "甲"}}


def test_feedback_is_scoped_to_one_explicit_shard(tmp_path):
    with Archive(tmp_path / "反馈") as db:
        db.add_shard("一", records(10))
        db.add_shard("二", records(20))
        with pytest.raises(MemoryDBError, match="one explicit shard"):
            db.search(feedback={"positive": ["0"]})
        result = db.search(shards="一", feedback={"positive": ["0"]})
        assert [(h["shard"], h["id"]) for h in result["hits"]] == [("一", "2")]
        no_match = {"attrs": {"组": "乙"}}
        assert db.search(shards="一", filter=no_match)["stats"]["pruned_by_attrs"] == 1
        # A cached empty route must not bypass feedback seed validation.
        with pytest.raises(MemoryDBError, match="feedback example outside"):
            db.search(shards="一", feedback={"positive": ["0"]}, filter=no_match)
        with pytest.raises(MemoryDBError, match="unknown feedback"):
            db.search(shards="一", feedback={"positive": ["absent"]}, filter=no_match)


def test_stream_publish_reopen_route_and_get(tmp_path):
    root = tmp_path / "分片"
    with Archive(root, max_open=1) as db:
        for name, start in [("三月", 10), ("四月", 20), ("五月", 30)]:
            meta = db.add_shard(name, records(start), batch_size=2)
            assert meta["live"] == 3
            assert (meta["min_timestamp"], meta["max_timestamp"]) == (start, start + 2)
            assert meta["snapshot_bytes"] > 0
        assert len(db.shards()) == 3
        assert db.stats()["open_shards"] == []
    with Archive(root, max_open=1) as db:
        assert db.stats()["live"] == 9
        data = db.search(filter={"from": 12, "until": 30}, limit=8)
        assert [item["timestamp"] for item in data["hits"]] == [22, 21, 20, 12]
        stats = data["stats"]
        assert (stats["pruned_by_time"], stats["shards_searched"], stats["cold_opens"]) == (1, 2, 2)
        assert stats["exhaustive"] and stats["scored"] == 4
        assert len(db.stats()["open_shards"]) == 1
        assert db.get("四月", "1")["timestamp"] == 21
        assert db.search(shards="四月")["stats"]["cache_hits"] == 1
        assert db.get("五月", "absent") is None
        assert db.stats()["open_shards"] == ["五月"]
        scoped = db.search(shards=["四月", "四月", "五月"], filter={"until": 30})
        assert scoped["stats"]["pruned_by_name"] == scoped["stats"]["pruned_by_time"] == 1
        assert {hit["shard"] for hit in scoped["hits"]} == {"四月"}
        assert db.search(shards=[])["hits"] == []
        assert db.search(filter={"from": 33})["stats"]["cold_opens"] == 0
        assert json.dumps(data)
    db.close()
    with pytest.raises(MemoryDBError, match="closed archive"):
        db.search()


def test_cached_shards_are_used_before_eviction(tmp_path):
    with Archive(tmp_path, max_open=2) as db:
        for shard in ("a", "b", "c"):
            db.add_shard(shard, records(0))
        db.get("b", "1")
        db.get("c", "1")
        db.get("b", "2")
        assert db.stats()["open_shards"] == ["c", "b"]
        run = db.search("项目交接")
        assert (run["stats"]["cache_hits"], run["stats"]["cold_opens"]) == (2, 1)
        assert len(db.stats()["open_shards"]) == 2


def test_route_cache_does_not_cache_hits_or_miss_new_publications(tmp_path):
    with Archive(tmp_path) as db:
        assert not db.search()["stats"]["route_cached"]
        assert db.search()["stats"]["route_cached"]
        db.add_shard("first", records(10))
        result = db.search(filter={"all_clues": ["设计"]})
        assert not result["stats"]["route_cached"]
        assert [hit["id"] for hit in result["hits"]] == ["1"]
        result = db.search(filter={"all_clues": ["开发"]})
        assert not result["stats"]["route_cached"]
        assert [hit["id"] for hit in result["hits"]] == ["2", "0"]
        again = db.search(filter={"all_clues": ["开发"], "exclude_ids": ["2"]})
        assert again["stats"]["route_cached"]
        assert [hit["id"] for hit in again["hits"]] == ["0"]
        with Archive(tmp_path) as writer:
            writer.add_shard("next", records(15))
        result = db.search()
        assert not result["stats"]["route_cached"]
        assert result["stats"]["shards_searched"] == 2
        assert len(result["hits"]) == 6


def test_hybrid_encoder_once_and_cross_shard_ids(tmp_path):
    class Encoder:
        dimension = 2
        calls = []

        def encode(self, texts, *, query=False):
            self.calls.append((query, len(texts)))
            return [[1.0, 0.0] if query or "苹果" in text else [0.0, 1.0] for text in texts]

    encoder = Encoder()
    with Archive(tmp_path, encoder=encoder) as db:
        for i, name in enumerate(("b", "a", "c")):
            rows = [{"id": "x", "text": "苹果", "timestamp": 100,
                     "clues": ["水果"], "attrs": {"类别": "食物"}},
                    {"id": "y", "text": "番茄", "timestamp": 100 + i}]
            db.add_shard(name, rows, batch_size=1)
            assert all("vector" not in row for row in rows)
        assert encoder.calls == [(False, 1)] * 6
        opts = {"clues": ["水果"], "near": {"at": 101, "half_life": 10},
                "filter": {"all_clues": ["水果"], "attrs": {"类别": "食物"}}}
        result = db.search("苹果", **opts)
        assert encoder.calls == [(False, 1)] * 6 + [(True, 1)]
        assert [(h["shard"], h["id"]) for h in result["hits"]] == [
            ("a", "x"), ("b", "x"), ("c", "x")
        ]
        assert result["hits"][0]["evidence"]["semantic"] == pytest.approx(1.0)
        assert db.search("苹果", limit=1, offset=1, vector=[1, 0], **opts)["hits"] == result["hits"][1:2]
        assert db.search("苹果", filter={"from": 1000}, weights={"lexical": 0})["hits"] == []
        assert len(encoder.calls) == 7
    with Archive(tmp_path) as db:
        assert db.dimension == 2
        assert db.search(vector=[0, 1], limit=1)["hits"][0]["id"] == "y"
    with pytest.raises(MemoryDBError, match="dimension"):
        Archive(tmp_path, dimension=3)


def test_time_bounds_skip_older_shards_but_keep_score_ties(tmp_path):
    with Archive(tmp_path, max_open=1) as db:
        db.add_shard("old", records(-50))
        db.add_shard("middle", records(10))
        db.add_shard("late", records(20))
        db.add_shard("latest", records(20))
        recent = db.search(limit=1)
        # The catalog's name tie-break proves which of the two latest
        # shards wins Top-1. Offset 1 must still visit both of them.
        assert recent["stats"]["pruned_by_rank"] == 3
        assert recent["hits"][0]["shard"] == "late"
        second = db.search(offset=1, limit=1)
        assert second["hits"][0]["shard"] == "latest"
        assert second["stats"]["shards_searched"] == 2
        close = db.search(near={"at": 9, "half_life": 0.01}, limit=1)
        assert close["stats"]["shards_searched"] == 1
        assert close["hits"][0]["timestamp"] == 10
        assert db.search("项目", limit=1)["stats"]["pruned_by_rank"] == 0


def test_time_pages_match_unpruned_across_overlapping_shards(tmp_path):
    rng = Random(371)
    with Archive(tmp_path, max_open=6) as db:
        for i in range(6):
            db.add_shard(f"s{i}", [
                dict(id=str(j), timestamp=rng.randrange(40) + 12 * i,
                     tags=["keep" if j % 2 else "skip"]) for j in range(33)
            ])
        for _ in range(35):
            query = dict(limit=rng.randrange(1, 13), offset=rng.randrange(7),
                         filter={"from": rng.randrange(55), "until": rng.randrange(55, 110),
                                 "all_tags": ["keep"]})
            if rng.randrange(2):
                query["near"] = {"at": rng.randrange(110), "half_life": 2.0}
            # An explicit empty weights object preserves native defaults but
            # disables the archive's optimistic interval pruning.
            assert db.search(**query)["hits"] == db.search(weights={}, **query)["hits"]


def test_unpublished_batches_are_never_visible(tmp_path, monkeypatch):
    untouched = tmp_path / "user-file"
    untouched.write_text("keep")

    def broken():
        yield from records(0)
        raise RuntimeError("import interrupted")

    def fail_checkpoint(_):
        raise OSError("simulated checkpoint failure")

    with Archive(tmp_path) as db:
        db.add_shard("good", records(10))
        with pytest.raises(RuntimeError, match="interrupted"):
            db.add_shard("bad", broken(), batch_size=1)
        with pytest.raises(MemoryDBError, match="repeated ID"):
            db.add_shard("bad", [{"id": "x"}, {"id": "x"}], batch_size=1)
        with pytest.raises(MemoryDBError, match="empty"):
            db.add_shard("bad", [])
        with pytest.raises(MemoryDBError, match="already exists"):
            db.add_shard("good", records(101))
        with monkeypatch.context() as patch:
            patch.setattr(MemoryDB, "checkpoint", fail_checkpoint)
            with pytest.raises(OSError, match="simulated"):
                db.add_shard("bad", records(20))
    with Archive(tmp_path) as db:
        assert [row["name"] for row in db.shards()] == ["good"]
        assert db.stats()["live"] == 3
        db.add_shard("bad", records(30))
        assert db.stats()["live"] == 6
    assert untouched.read_text() == "keep"


def test_abrupt_process_exit_leaves_only_prior_publications(tmp_path):
    with Archive(tmp_path) as db:
        db.add_shard("first", records(0))
    code = """
from memorybatter.archive import Archive
import os, sys
def source():
    yield dict(id="start")
    os._exit(27)
Archive(sys.argv[1]).add_shard("next", source(), batch_size=1)
"""
    source = Path(__file__).resolve().parents[1]
    setup = f"import sys; sys.path.insert(0, {str(source)!r})\n"
    result = subprocess.run([sys.executable, "-c", setup + code, str(tmp_path)], timeout=60)
    assert result.returncode == 27
    with Archive(tmp_path) as db:
        assert [row["name"] for row in db.shards()] == ["first"]
        assert db.search()["hits"][0]["shard"] == "first"
        db.add_shard("next", records(50))
        assert db.stats()["live"] == 6


def test_reject_path_traversal_and_missing_wal(tmp_path):
    with Archive(tmp_path) as db:
        for name in ["", ".", "..", "../escape", r"..\bad", "C:bad", "/tmp", "a\0b", "a.", "z" * 129]:
            with pytest.raises(MemoryDBError, match="shard name"):
                db.add_shard(name, records(0))
        db.add_shard("safe", records(10))
    path = next(tmp_path.glob("part-*/memory.wal"))
    path.rename(path.with_name("saved.wal"))
    with Archive(tmp_path) as db:
        with pytest.raises(MemoryDBError, match="missing"):
            db.search()
        assert not path.exists()
    catalog = sqlite3.connect(tmp_path / "archive.sqlite3")
    with catalog:
        catalog.execute("UPDATE shards SET storage = '../escape'")
    catalog.close()
    with Archive(tmp_path) as db:
        with pytest.raises(MemoryDBError, match="location"):
            db.get("safe", "x")


def test_empty_route_validates_requests(tmp_path):
    with pytest.raises(MemoryDBError):
        Archive(tmp_path, max_open=0)
    with Archive(tmp_path, dimension=2) as db:
        for request in (dict(offset=-1), dict(limit=True), dict(limit=10001),
                        dict(shards=["absent"]), dict(filter={"from": 2, "until": 2}),
                        dict(filter={"from": 1 << 63}), dict(vector=[0, 0]),
                        dict(filter={"unknown": True}), dict(typo=True)):
            with pytest.raises(MemoryDBError):
                db.search(**request)


def test_threaded_reads_share_one_lru(tmp_path):
    with Archive(tmp_path, max_open=1) as db:
        db.add_shard("a", records(0))
        db.add_shard("b", records(10))
        with ThreadPoolExecutor(max_workers=3) as executor:
            tasks = [executor.submit(db.search, shards=name) for name in ["a", "b"] * 4]
            assert [t.result()["hits"][0]["timestamp"] for t in tasks] == [2, 12] * 4
        assert len(db.stats()["open_shards"]) == 1


def test_preload_preserves_requested_residents_and_reports_sources(tmp_path):
    with Archive(tmp_path, max_open=2) as db:
        for name in ("a", "b", "c"):
            db.add_shard(name, records(1))
    with Archive(tmp_path, max_open=2) as db:
        first = db.preload(["a", "b", "a"])
        assert first["cold_opens"] == 2 and first["cache_hits"] == 0
        assert first["open_shards"] == ["a", "b"] and first["evicted"] == []
        assert first["elapsed_us"] >= first["open_us"] >= 0
        assert all(row["snapshot_loaded"] and row["source"] == "snapshot"
                   for row in first["shards"].values())
        # c is cold and a is the oldest resident. Only b should be evicted.
        second = db.preload(name for name in ["c", "a"])
        assert second["cold_opens"] == second["cache_hits"] == 1
        assert second["evicted"] == ["b"]
        assert second["open_shards"] == ["c", "a"]
        assert second["shards"]["a"]["source"] == "cache"
        assert second["shards"]["a"]["snapshot_loaded"]
        assert second["shards"]["a"]["live"] == 3
        assert db.preload("c")["cache_hits"] == 1
        assert db.preload([])["open_shards"] == ["a", "c"]
        search = db.search("项目", shards=["c", "a"])
        assert search["stats"]["cache_hits"] == 2
        assert search["stats"]["shards"]["a"]["snapshot_loaded"]
        assert json.dumps(second)


def test_preload_reports_log_recovery_without_snapshot(tmp_path):
    with Archive(tmp_path) as db:
        db.add_shard("only", records(10))
    snapshot = next(tmp_path.glob("part-*/index.snap"))
    snapshot.rename(snapshot.with_name("backup.snap"))
    with Archive(tmp_path) as db:
        load = db.preload("only")["shards"]["only"]
        assert load["source"] == "wal" and not load["snapshot_loaded"]
        hot = db.preload("only")["shards"]["only"]
        assert hot["source"] == "cache" and not hot["snapshot_loaded"]
        assert db.get("only", "1")["timestamp"] == 11


def test_preload_invalid_requests_leave_lru_intact(tmp_path):
    with Archive(tmp_path, max_open=2) as db:
        for name in ("a", "b", "c"):
            db.add_shard(name, records(1))
        db.preload(["a", "b"])
        for request in (["c", "a", "b"], ["c", "missing"], ["c", ".."], None, 1, ""):
            with pytest.raises(MemoryDBError):
                db.preload(request)
            assert db.stats()["open_shards"] == ["a", "b"]
    with pytest.raises(MemoryDBError, match="closed"):
        db.preload("a")


def test_attr_routes_exact_keys_and_values_and_cache_isolation(tmp_path):
    with Archive(tmp_path, max_open=1) as db:
        for name, site, start in (("A", "East", 10), ("B", "east", 20), ("C", "北", 30)):
            db.add_shard(name, [
                dict(id="1", attrs={"站点": site, "窗口": ""}, timestamp=start),
                dict(id="2", attrs={"站点": site, "窗口": "2"}, timestamp=start + 1),
            ])
        db.add_shard("D", [{"id": "1", "timestamp": 40}])
        first = db.search(filter={"attrs": {"站点": "East", "窗口": ""}})
        assert [(h["shard"], h["id"]) for h in first["hits"]] == [("A", "1")]
        assert first["stats"]["pruned_by_attrs"] == 3
        assert first["stats"]["cold_opens"] == 1 and not first["stats"]["route_cached"]
        repeated = db.search(filter={"attrs": {"窗口": "", "站点": "East"}})
        assert repeated["stats"]["route_cached"] and repeated["hits"] == first["hits"]
        second = db.search(filter={"attrs": {"窗口": "2", "站点": "east"}})
        assert not second["stats"]["route_cached"]
        assert [(h["shard"], h["id"]) for h in second["hits"]] == [("B", "2")]
        missing = db.search(filter={"attrs": {"站点": "east "}})
        assert missing["hits"] == [] and missing["stats"]["pruned_by_attrs"] == 4
        assert missing["stats"]["shards_searched"] == missing["stats"]["cold_opens"] == 0
        assert db.search(filter={"attrs": {"站點": "east"}})["stats"]["pruned_by_attrs"] == 4
        subset = db.search(shards=["A", "B", "C"],
                           filter={"from": 20, "attrs": {"站点": "北"}})
        stats = subset["stats"]
        assert stats["pruned_by_time"] == stats["pruned_by_attrs"] == stats["pruned_by_name"] == 1
        assert stats["shards_searched"] == 1 and subset["hits"][0]["shard"] == "C"
        with pytest.raises(MemoryDBError):
            db.search(filter={"attrs": {"站点": 2}})
        with pytest.raises(MemoryDBError):
            db.search(filter={"attrs": {"": "bad"}})


def test_attrs_fallback_for_high_cardinality_and_oversized_data(tmp_path):
    with Archive(tmp_path) as db:
        db.add_shard("dense", [
            dict(id=str(i), attrs={"序号": str(i), "组": "东"}) for i in range(110)
        ], batch_size=5)
        db.add_shard("sparse", [dict(id="s", attrs={"序号": "4", "组": "西"})])
        high = db.search(filter={"attrs": {"序号": "109"}})
        assert high["hits"][0]["id"] == "109"
        assert high["stats"]["attrs_fallback"] == 1
        assert high["stats"]["pruned_by_attrs"] == 1
        no_match = db.search(filter={"attrs": {"序号": "404"}})
        assert no_match["hits"] == []
        assert no_match["stats"]["shards_searched"] == 1
        # An independently known key can still disprove a match.
        other = db.search(filter={"attrs": {"序号": "4", "组": "西"}})
        assert other["stats"]["pruned_by_attrs"] == 1
        assert other["stats"]["attrs_fallback"] == 0
        assert other["hits"][0]["shard"] == "sparse"
        db.add_shard("wide", [dict(id="wide", attrs={str(i): "ok" for i in range(80)})])
        wide = db.search(shards="wide", filter={"attrs": {"79": "ok"}})
        assert wide["hits"] and wide["stats"]["attrs_fallback"] == 1
        large = {str(i): "x" * 4000 for i in range(5)}
        db.add_shard("large", [dict(id="large", attrs=large)])
        huge = db.search(shards="large", filter={"attrs": {"0": large["0"]}})
        assert huge["hits"] and huge["stats"]["attrs_fallback"] == 1


def test_legacy_catalog_and_corrupt_summary_stay_searchable(tmp_path):
    with Archive(tmp_path) as db:
        db.add_shard("old", records(0))
    catalog = sqlite3.connect(tmp_path / "archive.sqlite3")
    with catalog:
        # Original v1 catalogs had no optional attribute table.
        catalog.execute("DROP TABLE shard_attrs_v1")
    with Archive(tmp_path) as db:
        db.add_shard("new", records(10))
        matching = db.search(filter={"attrs": {"组": "甲"}})
        assert matching["stats"]["attrs_fallback"] == 1 and len(matching["hits"]) == 6
        mismatch = db.search(filter={"attrs": {"组": "外"}})
        assert mismatch["stats"]["pruned_by_attrs"] == 1
        assert mismatch["stats"]["shards_searched"] == 1
        with catalog:
            catalog.execute("UPDATE shard_attrs_v1 SET payload = ?", (b"{}",))
        recovered = db.search(filter={"attrs": {"组": "甲"}})
        assert not recovered["stats"]["route_cached"]
        assert recovered["stats"]["attrs_fallback"] == 2
        assert recovered["hits"] == matching["hits"]
    catalog.close()


def test_reused_attribute_mapping_and_joint_filter_do_not_hide_matches(tmp_path):
    def feed():
        attrs = {}
        for i, value in enumerate(("甲", "乙", "丙")):
            attrs.update({"分组": value, "位置": str(i)})
            yield {"id": value, "attrs": attrs}

    with Archive(tmp_path) as db:
        db.add_shard("first", feed())
        for value in ("甲", "乙", "丙"):
            assert db.search(filter={"attrs": {"分组": value}})["hits"][0]["id"] == value
        # Each requested pair occurs in the shard, but never on the same row.
        query = {"attrs": {"分组": "甲", "位置": "1"}}
        empty = db.search(filter=query)
        assert empty["stats"]["shards_searched"] == 1 and not empty["hits"]
        db.add_shard("second", [{"id": "hit", "attrs": query["attrs"]}])
        refreshed = db.search(filter=query)
        assert not refreshed["stats"]["route_cached"]
        assert refreshed["hits"][0]["id"] == "hit"


def test_routed_attribute_search_matches_full_scan_with_mixed_cardinality(tmp_path):
    rng = Random(7209)
    population = []
    with Archive(tmp_path, max_open=5) as db:
        for i in range(5):
            shard = f"part-{i}"
            rows = []
            for j in range(73):
                attrs = {"区域": str(i % 3), "序号": str(j if i % 2 else j % 7)}
                if rng.randrange(3):
                    attrs["标记"] = rng.choice(["Q", "q", ""])
                row = dict(id=str(j), timestamp=100 * i + j, attrs=attrs)
                rows.append(row)
                population.append((shard, row))
            db.add_shard(shard, rows, batch_size=32)
        db.preload([f"part-{i}" for i in range(5)])
        for _ in range(36):
            attrs = rng.choice(population)[1]["attrs"].copy()
            if rng.randrange(2):
                attrs.pop("区域")
            if rng.randrange(2):
                attrs.pop("序号")
            start, stop = rng.randrange(200), rng.randrange(200, 500)
            offset, limit = rng.randrange(3), rng.randrange(1, 8)
            expected = [
                (name, row["id"]) for name, row in reversed(population)
                if start <= row["timestamp"] < stop and attrs.items() <= row["attrs"].items()
            ]
            result = db.search(filter={"attrs": attrs, "from": start, "until": stop},
                               limit=limit, offset=offset)
            assert [(h["shard"], h["id"]) for h in result["hits"]] == expected[offset:offset + limit]
            stats = result["stats"]
            assert sum(stats[key] for key in (
                "shards_searched", "pruned_by_name", "pruned_by_time",
                "pruned_by_attrs", "pruned_by_labels", "pruned_by_rank"
            )) == stats["shards_total"]
