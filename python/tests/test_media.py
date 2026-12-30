"""Media library integration, transaction and grouping tests with the real native engine."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from memorybatter import MediaDB, MemoryDBError
from memorybatter._media_store import read_settings


ROOT = Path(__file__).resolve().parents[2]


def image(path, color="red"):
    Image = pytest.importorskip("PIL.Image")
    Image.new("RGB", (130, 80), color).save(path)
    return path


def test_batch_image_retrieval_order_metadata_and_index_switch(tmp_path):
    root = tmp_path / "photos.mbdb"
    files = [image(tmp_path / (c + ".png"), c) for c in ("red", "blue", "lime", "black")]
    with MediaDB(root) as db:
        assert db.stats()["visual"]["graph"] == {"m": 0, "ef_construction": 4}
        for i, path in enumerate(files):
            db.index_file(path, timestamp=i + 1, clues=["调色"], source_id=str(i))
        examples = [db.image_vector(path) for path in files]
        vectors = [examples[i % 4] for i in range(21)]
        assert not db.search_vectors([])
        for params in (dict(limit=2), dict(limit=1, offset=1, mode="exact", explain=False,
                                          include_text=False, filter={"from": 2, "all_clues": ["调色"]}),
                       dict(limit=5, min_score=0.7, kind="image"), dict(source_id="not-found")):
            batch = db.search_vectors(iter(vectors), **params)
            assert [r["hits"] for r in batch] == [db.search(visual_vector=v, **params)["hits"] for v in vectors]
            assert [row["stats"]["batch_size"] for row in batch] == [16] * 16 + [5] * 5
            assert all(r["stats"]["elapsed_us"] > 0 for r in batch)
        with pytest.raises(ValueError):
            db.search_vectors([None])
        with pytest.raises(ValueError):
            db.search_vectors([vectors[0]], text="bad")
        db.checkpoint()
    with MediaDB(root, graph="hnsw") as db:
        assert db.stats()["visual"]["graph"]["m"] == 16
        assert db.search(image=files[2])["hits"][0]["source"]["id"] == "2"
    with MediaDB(vision=None) as db:
        with pytest.raises(ValueError, match="no visual"):
            db.search_vectors(vectors)


def test_opt_in_result_cache_keys_and_invalidation(tmp_path):
    red = image(tmp_path / "one.png")
    blue = image(tmp_path / "two.png", "blue")
    query = image(tmp_path / "ref.png")
    with pytest.raises(ValueError, match="cache_bytes"):
        MediaDB(cache_bytes=True)
    with MediaDB(cache_bytes=1 << 20) as db:
        db.index_file(red, source_id="one")
        db.index_file(blue, source_id="two")
        result = db.search(image=query, limit=1)
        assert not result["stats"]["cache_hit"]
        assert result["hits"][0]["source"]["id"] == "one"
        result["hits"][0]["source"]["id"] = "corrupted"
        hit = db.search(image=query, limit=1)
        assert hit["stats"]["cache_hit"] and hit["stats"]["engine_us"] == 0
        assert hit["stats"]["channels"]["visual"]["plan"] == "cache"
        assert hit["hits"][0]["source"]["id"] == "one"
        assert not db.search(image=query, limit=1, explain=False)["stats"]["cache_hit"]
        restricted = db.search(image=query, limit=1, filter={"attrs": {"mb.source": "two"}})
        assert not restricted["stats"]["cache_hit"] and restricted["hits"][0]["source"]["id"] == "two"
        assert db.search(image=query, limit=1, source_id="two")["stats"]["cache_hit"]
        image(query, "blue")
        assert db.search(image=query, limit=1)["hits"][0]["source"]["id"] == "two"
        assert db.stats()["result_cache"]["entries"] == 4
        db.clear_result_cache()
        assert db.stats()["result_cache"]["bytes"] == 0
        v = db.image_vector(red)
        db.search(visual_vector=v)
        assert db.search(visual_vector=v)["stats"]["cache_hit"]
        assert db.index_file(red, source_id="one")["unchanged"]
        assert db.search(visual_vector=v)["stats"]["cache_hit"]
        db.index_file(red, source_id="one", tags=["变更"])
        assert db.stats()["result_cache"]["entries"] == 0
        assert db.search(visual_vector=v)["hits"][0]["tags"] == ["变更"]
        db.compact()
        assert not db.search(visual_vector=v)["stats"]["cache_hit"]
        db.delete("one")
        assert db.search(visual_vector=v)["hits"][0]["source"]["id"] == "two"


def test_cache_is_bounded_and_fusion_matches_without_cache(tmp_path):
    path = image(tmp_path / "red.png")
    with MediaDB(cache_bytes=1) as db:
        db.index_file(path)
        assert db.search("红色")["hits"] and not db.search("红色")["stats"]["cache_hit"]
        assert db.stats()["result_cache"]["entries"] == 0
    with MediaDB(cache_bytes=10_000) as db:
        db.index_file(path)
        answers = db.search("红色")
        cached = db.search("红色")
        assert cached["stats"]["cache_hit"] and answers["hits"] == cached["hits"]
        for i in range(30):
            db.search(f"红色 {i}")
        report = db.stats()["result_cache"]
        assert 0 < report["entries"] < 30 and report["bytes"] <= 10_000
        assert not db.search("红色")["stats"]["cache_hit"]


def test_plain_text_metadata_hard_filters_and_locations(tmp_path):
    root = tmp_path / "mine.mbdb"
    txt = tmp_path / "笔记.md"
    txt.write_text("一二三四五六七\n讨论木星公转\n最后一行", encoding="utf-8-sig")
    with MediaDB(root) as db:
        result = db.index_file(txt, source_id="notes", tags=["研究"], clues=["天文"],
                               attrs={"团队": "甲"}, timestamp=456, chunk_size=11, overlap=2)
        assert result["parts"] >= 2 and result["images"] == 0
        query = {"filter": {"all_clues": ["天文"], "all_tags": ["研究"], "attrs": {"团队": "甲"},
                            "from": 456, "until": 457, "contains": ["木星"]}}
        hit = db.search("公转", **query)["hits"][0]
        assert hit["source"]["path"] == str(txt.resolve())
        assert hit["attrs"] == {"团队": "甲"}
        assert hit["location"]["line"] <= 2 <= hit["location"]["last_line"]
        assert hit["source"]["kind"] == "text"
        assert hit["evidence"]["text"]["features"]["lexical"] > 0
        assert db.search("木星", filter={"until": 456})["hits"] == []
        assert db.search("木星", source_id="wrong")["hits"] == []
        assert db.search("木星", extension="csv")["hits"] == []
        assert db.search("木星", extension=".MD", kind="text", source_id="notes")["hits"]
        with pytest.raises(ValueError, match="reserved"):
            db.index_file(txt, attrs={"mb.source": "spoof"})
        with pytest.raises(ValueError, match="Conflicting"):
            db.search("木星", source_id="a", filter={"attrs": {"mb.source": "b"}})
        slim = db.search("公转", **query, explain=False, include_text=False)["hits"][0]
        assert "text" not in slim and "evidence" not in slim
        manifest = db.source("notes")
        manifest["path"] = "changed"
        assert db.sources()[0]["path"] == db.source("notes")["path"] != "changed"
        db.checkpoint()
    with MediaDB(root) as db:
        assert db.stats()["text"]["snapshot_loaded"]
        assert db.search("木星", **query)["hits"][0]["id"] == hit["id"]
        db.close()
        with pytest.raises(MemoryDBError, match="closed"):
            db.search()


def test_stream_updates_skip_unchanged_and_delete_all_fragments(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("城市,天气\n杭州,晴天\n北京,小雨\n上海,雾", encoding="utf8")
    root = tmp_path / "library"
    with MediaDB(root, vision=None) as db:
        first = db.index_file(path, batch_size=1)
        old_version = db.stats()["text"]["version"]
        assert db.index_file(path, batch_size=5)["unchanged"]
        assert old_version == db.stats()["text"]["version"]
        assert len(db.search()["hits"]) == 4
        assert db.search("小雨")["hits"][0]["location"]["row"] == 3
        path.write_text("大连,大雪", encoding="utf8")
        new = db.index_file(path, batch_size=1)
        assert old_version < db.stats()["text"]["version"]
        assert new["id"] == first["id"] and new["parts"] == 1
        assert not db.search(filter={"contains": ["上海"]})["hits"]
        assert db.stats()["text"]["tombstones"] >= 4
        assert db.index_file(path, tags=["冬天"])["unchanged"] is False
        db.compact()
        assert db.stats()["text"]["tombstones"] == 0
        assert db.delete(first["id"]) and not db.delete(first["id"])
        assert path.is_file() and not db.search()["hits"]
    with MediaDB(root, vision=None) as db:
        assert not db.stats()["files"] and db.search()["hits"] == []


def test_model_free_image_search_color_image_vector_and_hard_time(tmp_path):
    red = image(tmp_path / "a.png", "red")
    blue = image(tmp_path / "b.jpg", "blue")
    green = image(tmp_path / "c.bmp", "lime")
    with MediaDB(tmp_path / "db") as db:
        for i, p in enumerate((red, blue, green)):
            db.index_file(p, source_id=p.stem, timestamp=i + 10)
        assert db.search("蓝色")["hits"][0]["source"]["id"] == "b"
        assert db.search("绿色")["hits"][0]["source"]["id"] == "c"
        assert db.search("red", channel="visual")["hits"][0]["location"]["color"] == "red"
        assert db.search(image=green)["hits"][0]["score"] == pytest.approx(1, abs=1e-5)
        vector = db.image_vector(blue)
        found = db.search(visual_vector=vector, limit=1)["hits"][0]
        assert found["source"]["id"] == "b"
        assert found["evidence"]["visual"]["features"]["semantic"] > 0.999
        assert db.search(image=red, filter={"from": 11, "until": 12})["hits"][0]["source"]["id"] == "b"
        assert db.search(image=green, kind="text")["hits"] == []
        assert not db.search(image=green, filter={"ranges": {"mb.width": {"lt": 110}}})["hits"]
        with pytest.raises(ValueError):
            db.search("自然语言", channel="visual")
        with pytest.raises(ValueError):
            db.search("描述", visual_vector=vector)
        assert db.stats()["images"] == 3
        assert db.delete("b")
        assert db.stats()["images"] == 2 and not db.search(image=blue, source_id="b")["hits"]


class TinyText:
    dimension = 2
    model_id = "test-text-v1"

    def encode(self, texts, *, query):
        return [[1, 0] if "茶" in s else [0, 1] for s in texts]


class TinyVision:
    dimension = 2
    model_id = "test-visual-v1"

    def encode_text(self, text):
        return [1, 0] if "茶" in text else [0, 1]

    def encode_image(self, img):
        return [1, 0] if img.getpixel((0, 0))[0] else [0, 1]

    def encode_images(self, images):
        return [self.encode_image(pic) for pic in images]


class TinyOCR:
    def recognize(self, img):
        return "茶馆扫码 LT-3281" if img.getpixel((0, 0))[0] else "编号 BC-5410"


def test_text_and_vision_never_share_coordinates_and_ocr_provenance(tmp_path):
    path = tmp_path / "db"
    first = image(tmp_path / "snap.png")
    second = image(tmp_path / "frame.png", "blue")
    txt = tmp_path / "other.txt"
    txt.write_text("未指定文档", encoding="utf-8")
    with MediaDB(path, encoder=TinyText(), vision=TinyVision(), ocr=TinyOCR()) as db:
        for p in (first, second, txt):
            db.index_file(p, source_id=p.stem)
        actual = db.search("茶馆", limit=1)
        hit = actual["hits"][0]
        assert actual["stats"]["plan"] == "fusion"
        assert set(hit["evidence"]) == {"text", "visual"}
        assert hit["source"]["id"] == "snap" and hit["location"]["origin"] == "ocr"
        assert hit["evidence"]["text"]["exact_phrase"]
        assert db.search("LT-3281", filter={"contains": ["LT-3281"]})["hits"][0]["text"] == "茶馆扫码 LT-3281"
        assert db.search("茶馆", kind="text")["stats"]["plan"] == "text"
        assert db.search(image=second, text="茶馆")["hits"][0]["source"]["id"] == "frame"
        assert db.stats()["text"]["dimension"] == 2
        assert db.stats()["visual"]["dimension"] == 17
        with pytest.raises(MemoryDBError):
            MediaDB(path, encoder=TinyText(), vision=TinyVision())
    with pytest.raises(MemoryDBError, match="mismatch"):
        MediaDB(path, encoder=TinyText(), vision="pixels")
    assert read_settings(path)["text"][0] == "test-text-v1"


def test_failure_between_indexes_rolls_back_generation(tmp_path, monkeypatch):
    asset = image(tmp_path / "art.png", "blue")
    root = tmp_path / "catalog"
    with MediaDB(root) as db:
        old = db.index_file(asset)
        image(asset, "red")
        original = db._visual.apply
        def interrupt(**args):
            if args.get("upsert"):
                raise RuntimeError("injected failure before visual commit")
            return original(**args)
        monkeypatch.setattr(db._visual, "apply", interrupt)
        with pytest.raises(RuntimeError, match="injected"):
            db.index_file(asset)
        assert db.stats()["text"]["live"] == db.stats()["visual"]["live"] == 1
        assert db.source(old["id"])["sha256"] == old["sha256"]
        assert db.search("蓝色")["hits"][0]["location"]["color"] == "blue"
    with MediaDB(root) as db:
        assert db.stats()["recovered"] == 0
        assert db.index_file(asset)["unchanged"] is False
        assert db.search("红色")["hits"][0]["location"]["color"] == "red"


def test_failed_publication_crossing_recovery_reservation_is_cleaned(tmp_path, monkeypatch):
    data = tmp_path / "list.csv"
    data.write_text("原记录\n", encoding="utf-8")
    root = tmp_path / "db"
    with MediaDB(root) as db:
        db.index_file(data, source_id="x")
        data.write_text("新记录\n" * 1137, encoding="utf-8")
        original = db._text.apply
        inserted = 0

        def interrupt(**kwargs):
            nonlocal inserted
            result = original(**kwargs)
            inserted += len(kwargs.get("upsert", ()))
            if kwargs.get("upsert") and inserted > 1024:
                raise OSError("injected error after second reservation")
            return result

        monkeypatch.setattr(db._text, "apply", interrupt)
        with pytest.raises(OSError, match="reservation"):
            db.index_file(data, source_id="x", batch_size=100)
        assert db.stats()["text"]["live"] == 1
        assert not db.search(filter={"contains": ["新记录"]})["hits"]
    with MediaDB(root) as db:
        assert db.stats()["recovered"] == 0
        assert db.search("原记录")["hits"][0]["source"]["id"] == "x"


@pytest.mark.parametrize("phase", ["before_switch", "after_switch"])
def test_recovery_after_real_process_exit_between_publication_steps(tmp_path, phase):
    asset = image(tmp_path / "secret.png", "blue")
    path = tmp_path / "db"
    with MediaDB(path) as db:
        db.index_file(asset, source_id="x")
        db.checkpoint()
    image(asset, "red")
    script = """
import os,sys
from memorybatter import MediaDB
db=MediaDB(sys.argv[1])
def crash(*a,**kw):
    os._exit(63)
if sys.argv[3]=='before_switch':
    db._visual.apply=crash
else:
    db._reclaim=crash
db.index_file(sys.argv[2],source_id='x')
"""
    result = subprocess.run([sys.executable, "-c", script, path, asset, phase],
                            env=dict(os.environ, PYTHONPATH=str(ROOT / "python")))
    assert result.returncode == 63
    with MediaDB(path) as db:
        assert db.stats()["recovered"] == 1
        assert db.stats()["text"]["live"] == db.stats()["visual"]["live"] == 1
        color = "blue" if phase == "before_switch" else "red"
        assert db.search(color, channel="visual")["hits"][0]["location"]["color"] == color
    with MediaDB(path) as db:
        assert db.stats()["recovered"] == 0


def test_directory_pair_subtitles_skip_hidden_own_db_and_report_failures(tmp_path):
    (tmp_path / "aa.md").write_bytes("项目合同".encode("gb18030"))
    (tmp_path / "bb.html").write_text("<script>私密脚本</script><p>桥梁施工</p>", encoding="utf-8")
    (tmp_path / "xx.js").write_bytes(b"\0binary")
    (tmp_path / ".secret.txt").write_text("ignored", encoding="ascii")
    (tmp_path / "voice.wav").write_bytes(b"unused when paired with captions")
    (tmp_path / "voice.srt").write_text("1\n00:00:02,500 --> 00:00:04,300\n早晨的机场\n", encoding="utf8")
    with MediaDB(tmp_path / "db") as db:
        report = db.index_directory(tmp_path)
        assert report["indexed"] == 3 and report["failed"] == 1
        assert db.index_directory(tmp_path)["unchanged"] == 3
        restricted = db.index_directory(tmp_path, extensions=["wav"])
        assert restricted["unchanged"] == 1 and restricted["failed"] == 0
        hit = db.search("机场", kind="audio", start_ms=2500, until_ms=3000)["hits"][0]
        assert hit["location"]["start_ms"] == 2500 and hit["location"]["end_ms"] == 4300
        assert db.search("机场", until_ms=2500)["hits"] == []
        assert not db.search(filter={"contains": ["私密脚本"]})["hits"]
        assert db.search("桥梁")["hits"][0]["source"]["kind"] == "html"
        assert db.search("合同")["hits"][0]["source"]["kind"] == "text"
        assert db.stats()["files"] == 3


def test_grouped_results_fill_pages_and_preserve_source_order(tmp_path):
    with MediaDB() as db:
        for i in range(4):
            path = tmp_path / f"{i}.csv"
            path.write_text("记录\n" * 70, encoding="utf-8")
            db.index_file(path, source_id=str(i), timestamp=i)
        assert len(db.search(limit=2)["hits"]) == 2
        result = db.search(limit=2, offset=1, group_by_source=True)
        assert [h["source"]["id"] for h in result["hits"]] == ["2", "1"]
        assert result["stats"]["pool"] > 70
        assert db.search(limit=2, group_by_source=True, pool=20)["stats"]["candidate_pool_full"]


def test_missing_index_refuses_silent_empty_recovery(tmp_path):
    root = tmp_path / "db"
    with MediaDB(root) as db:
        original = tmp_path / "test.txt"
        original.write_text("alpha", encoding="utf8")
        db.index_file(original)
    (root / "text.mbdb" / "memory.wal").unlink()
    with pytest.raises(MemoryDBError, match="missing index log"):
        MediaDB(root)
    assert not (root / "text.mbdb" / "memory.wal").exists()


def test_no_catalog_takeover(tmp_path):
    db = tmp_path / "db"
    with MediaDB(db):
        pass
    (db / "media.sqlite3").unlink()
    with pytest.raises(MemoryDBError, match="Missing media catalog"):
        MediaDB(db)
