# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end image -> independent text search, staged upgrades and one-hop evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from memorybatter import MediaDB, MemoryDBError, VisionEncoder
from memorybatter._media_store import read_settings
from memorybatter.vision import vision_directory


class Scene:
    dimension = 3
    model_id = "scenes-v1"

    def encode_image(self, image):
        return list(image.getpixel((0, 0)))

    def encode_images(self, images):
        return [self.encode_image(i) for i in images]

    def encode_text(self, text):
        if "火箭" in text:
            return [1, 0, 0]
        if "旅行" in text:
            return [0.5, 0.5, 0]
        return [0, 0, 1]

    def encode_passages(self, texts):
        for i, text in enumerate(texts):
            # Use explicit delimiters to test variable length private window IDs.
            start = 0
            for section in text.split("|"):
                if section:
                    yield i, start, start + len(section), self.encode_text(section)
                start += len(section) + 1


class UnrelatedTextSpace:
    dimension = 3
    model_id = "unrelated-v1"

    def encode(self, texts, *, query):
        # Even equal dimensions must never make BGE a CLIP target.
        return [[0, 0, 1] if "火箭" in t else [1, 0, 0] for t in texts]


class BareScene(Scene):
    # Only encode_text and encode_image, no tokenizer/window extension.
    def __getattribute__(self, name):
        if name == "encode_passages":
            raise AttributeError
        return super().__getattribute__(name)


def picture(tmp_path, name="ref.png"):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / name
    image.new("RGB", (72, 55), "red").save(path)
    return path


def doc(tmp_path, text, name="entry.md"):
    path = tmp_path / name
    path.write_text(text, encoding="utf8")
    return path


def ids(answer):
    return [h["source"]["id"] for h in answer["hits"]]


def validate(result):
    jsonschema = pytest.importorskip("jsonschema")
    file = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "media-result.schema.json"
    jsonschema.validate(result, json.loads(file.read_bytes()))


def test_image_finds_unattached_text_without_indexing_the_photo(tmp_path):
    ref = picture(tmp_path)
    with MediaDB(vision=BareScene(), encoder=UnrelatedTextSpace()) as db:
        db.index_file(doc(tmp_path, "海边散步", "火箭.txt"), source_id="wrong")
        db.index_file(doc(tmp_path, "新型火箭开始发射"), source_id="right", timestamp=30)
        assert db.stats()["images"] == 0 and db.stats()["cross"]["live"] == 2
        for channel in ["auto", "text", "cross"]:
            answer = db.search(image=ref, channel=channel, limit=1)
            assert ids(answer) == ["right"]
            assert answer["stats"]["plan"] == "cross"
            hit = answer["hits"][0]
            assert hit["evidence"]["cross"]["features"]["semantic"] == pytest.approx(1)
            assert hit["text"] == "新型火箭开始发射"
        assert not db.search(image=ref, channel="visual")["hits"]
        assert ids(db.search(image=ref, extension=".txt")) == ["wrong"]
        assert ids(db.search(image=ref, source_id="right", filter={"from": 30, "until": 31})) == ["right"]
        assert not db.search(image=ref, filter={"until": 30})["hits"]
        assert not db.search(image=ref, min_score=0.95, source_id="wrong")["hits"]
        assert db.search("火箭", channel="text")["stats"]["plan"] == "text"
        validate(answer)


def test_multiline_file_name_is_never_indexed_as_body():
    from memorybatter._cross import content_text
    row = {"attrs": {"mb.name": "海边\n火箭.txt"}, "text": "海边\n火箭.txt"}
    assert content_text(row) == ""
    row["text"] += "\n\n咖啡杯"
    assert content_text(row) == "\n咖啡杯"
    with pytest.raises(MemoryDBError):
        content_text(dict(row, text="other.txt\nbody"))


def test_cross_window_ids_dedup_offsets_and_grouping(tmp_path):
    ref = picture(tmp_path)
    path = doc(tmp_path, "一|二|火箭发射|火箭升空|火箭入轨")
    with MediaDB(tmp_path / "db", vision=Scene()) as db:
        db.index_file(path, source_id="story", tags=["活动"])
        db.index_file(doc(tmp_path, "旅行\n咖啡\n", "t.csv"), source_id="sheet")
        assert db.stats()["cross"]["live"] == 7
        result = db.search(image=ref, limit=2)
        assert ids(result) == ["story", "sheet"]
        assert result["stats"]["pool"] > 2
        assert ids(db.search(image=ref, group_by_source=True, limit=10)) == ["story", "sheet"]
        hit = result["hits"][0]
        sid = hit["id"]
        assert "#" not in sid and "span_start" not in hit["location"]
        assert db.search("火箭", channel="text")["hits"][0]["id"] == sid
        assert ids(db.search(image=ref, offset=1, limit=1)) == ["sheet"]
        specific = db.search(image=ref, filter={"ids": [sid], "contains": ["入轨"], "all_tags": ["活动"]})
        assert ids(specific) == ["story"]
        hit = specific["hits"][0]
        info = hit["evidence"]["cross"]
        assert hit["text"][info["start"]:info["end"]] == "火箭入轨"
        assert ids(db.search(image=ref, filter={"exclude_ids": [sid]})) == ["sheet", "sheet"]
        assert db.preview(hit) is None
        validate(specific)
        db.checkpoint()
    with MediaDB(tmp_path / "db", vision=Scene()) as db:
        assert db.stats()["cross"]["snapshot_loaded"]
        assert db.index_file(path, source_id="story", tags=["活动"])["unchanged"]
        assert db.delete("story")
        assert db.stats()["cross"]["live"] == 2
        db.compact()
        assert not db.stats()["cross"]["tombstones"]


def test_dominant_sheet_does_not_hide_other_sources_in_grouped_image_search(tmp_path):
    ref = picture(tmp_path)
    root = tmp_path / "group"
    with MediaDB(root, vision=Scene()) as db:
        db.index_notes([dict(text="咖啡", source_id="old", timestamp=1),
                        dict(text="旅行", source_id="private", timestamp=5)])
        # A naive widening loop would stop at 10,000 hits from just this file.
        sheet = doc(tmp_path, "火箭\n" * 10011, "all.csv")
        db.index_file(sheet, source_id="sheet", timestamp=3, batch_size=1024)
        db.index_notes([dict(text="旅行", source_id="ticket", timestamp=2),
                        dict(text="咖啡", source_id="new", timestamp=4)])
        db.checkpoint()
    with MediaDB(root, vision=Scene()) as db:
        v = db.image_vector(ref)
        hard = {"exclude_attrs": {"mb.source": ["private"]}, "from": 1, "until": 6}
        args = dict(channel="text", filter=hard, group_by_source=True, limit=4)
        for mode in ("auto", "exact", "fast"):
            result = db.search(visual_vector=v, mode=mode, **args)
            assert ids(result) == ["sheet", "ticket", "new", "old"]
            assert result["stats"]["pool"] == 4
            assert result["stats"]["channels"]["other_sources"]["scored"] == 3
            assert [h["timestamp"] for h in result["hits"]] == [3, 2, 4, 1]
            assert not result["stats"]["candidate_pool_full"]
            validate(result)
        paged = dict(args, offset=1, limit=2, explain=False, include_text=False)
        batch = db.search_vectors([v, v], **paged)
        assert all(ids(r) == ["ticket", "new"] for r in batch)
        assert all("text" not in h and "evidence" not in h for h in batch[0]["hits"])
        assert hard["exclude_attrs"]["mb.source"] == ["private"]
        assert ids(db.search(visual_vector=v, pool=5, **args)) == ["sheet"]
        assert ids(db.search(visual_vector=v, source_id="sheet", **args)) == ["sheet"]
        assert ids(db.search(visual_vector=v, min_score=0.8, **args)) == ["sheet", "ticket"]
        linked = db.search(visual_vector=v, association_window=5, **args)
        assert ids(linked) == ["sheet", "ticket", "new", "old"]
        assert linked["stats"]["associated"] == 3 and linked["stats"]["pool"] == 24
        assert "other_sources" in linked["stats"]["channels"]
        validate(linked)


def test_mixed_channels_batch_cache_and_hard_filters(tmp_path):
    ref = picture(tmp_path)
    root = tmp_path / "db"
    with MediaDB(root, vision=Scene(), cache_bytes=1 << 20) as db:
        db.index_file(ref, source_id="picture")
        path = doc(tmp_path, "天气|火箭飞行")
        db.index_file(path, source_id="launch", clues=["观察"], attrs={"tenant": "a"})
        db.index_file(doc(tmp_path, "旅行", "b.txt"), source_id="trip", clues=["记录"])
        vector = db.image_vector(ref)
        assert ids(db.search(image=ref, limit=2)) == ["picture", "launch"]
        assert ids(db.search(image=ref, kind="text", limit=1)) == ["launch"]
        assert ids(db.search(image=ref, channel="visual")) == ["picture"]
        assert ids(db.search(image=ref, channel="cross")) == ["launch", "trip"]
        assert db.search(visual_vector=vector, channel="text")["stats"]["cache_hit"]
        assert not db.search(image=ref, channel="text", filter={"attrs": {"tenant": "b"}})["hits"]
        assert ids(db.search(image=ref, channel="text", filter={"all_clues": ["观察"]})) == ["launch"]
        assert ids(db.search(image=ref, channel="text", filter={"exclude_clues": ["观察"]})) == ["trip"]
        for params in ({}, {"channel": "text"}, {"channel": "visual"}, {"extension": "md"},
                       {"limit": 1, "offset": 1, "group_by_source": True},
                       {"explain": False, "include_text": False, "mode": "exact"}):
            batch = db.search_vectors([vector] * 19, **params)
            expected = db.search(visual_vector=vector, **params)
            assert [r["stats"]["batch_size"] for r in batch] == [16] * 16 + [3] * 3
            assert all(r["hits"] == expected["hits"] for r in batch)
        hidden = db.search(image=ref, explain=False, include_text=False)["hits"]
        assert all("text" not in hit and "evidence" not in hit for hit in hidden)
        doc(tmp_path, "海边散步")
        db.index_file(path, source_id="launch")
        assert db.stats()["result_cache"]["entries"] == 0
        assert db.stats()["cross"]["live"] == 2
        assert ids(db.search(image=ref, channel="text", limit=1)) == ["trip"]
        validate(batch[0])
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["cross"]["live"] == 2
        assert not db.search(image=ref, filter={"contains": ["火箭"]})["hits"]


def test_same_caption_and_picture_fuse_into_one_hit(tmp_path):
    class OCR:
        def recognize(self, image):
            return "显示屏|火箭发射"
    with MediaDB(vision=Scene(), ocr=OCR()) as db:
        ref = picture(tmp_path)
        db.index_file(ref)
        answer = db.search(image=ref)
        assert len(answer["hits"]) == 1
        hit = answer["hits"][0]
        assert set(hit["evidence"]) == {"cross", "visual"}
        assert hit["evidence"]["cross"]["start"] == 4
        assert hit["text"] == "显示屏|火箭发射"
        assert db.preview(hit).size == (72, 55)
        validate(answer)


def test_calibration_tracks_live_windows_across_edits_and_batch_queries(tmp_path):
    pytest.importorskip("numpy")

    class TestVision(Scene, VisionEncoder):
        def __init__(self):
            pass

    root = tmp_path / "centered"
    body = doc(tmp_path, "火箭|" * 100 + "咖啡|" * 100)
    with MediaDB(root, vision=TestVision(), cache_bytes=1 << 20) as db:
        db.index_file(body, source_id="source")
        v = db.image_vector(picture(tmp_path))
        def search(**kwargs):
            return db.search(visual_vector=v, channel="cross", mode="exact", limit=1, **kwargs)
        centered = search()
        assert centered["stats"]["cross_shift"] > 0
        raw = search(calibrate_cross=False)
        assert raw["stats"]["cross_shift"] == 0 and not raw["stats"]["cache_hit"]
        assert raw["hits"][0]["score"] > centered["hits"][0]["score"]
        assert search()["stats"]["cache_hit"]
        batch = db.search_vectors([v] * 3, channel="text", mode="exact", limit=1)
        assert all(r["hits"] == centered["hits"] for r in batch)
        body.write_text("咖啡|" * 90, encoding="utf8")
        db.index_file(body, source_id="source")
        assert db.stats()["cross"]["live"] == 90
        assert search()["stats"]["cross_shift"] == 0
        db.index_file(doc(tmp_path, "火箭|" * 90, "later.txt"), source_id="launch")
        assert search()["stats"]["cross_shift"] > 0
        db.delete("launch")
        assert search()["stats"]["cross_shift"] == 0
        db.compact()
        validate(search())
    with MediaDB(root, vision=TestVision()) as db:
        assert db.search(visual_vector=v)["stats"]["cross_shift"] == 0


def test_long_seed_does_not_hide_candidates_outside_the_initial_pool(tmp_path):
    ref = picture(tmp_path)
    with MediaDB(vision=Scene()) as db:
        log = doc(tmp_path, "火箭|" * 160)
        context = dict(timestamp=500, clues=["项目"], tags=["工程"])
        db.index_file(log, source_id="seed", **context)
        db.index_file(doc(tmp_path, "机票", "tickets.txt"), source_id="travel", **context)
        db.index_file(doc(tmp_path, "机票", "other.md"), source_id="hidden", **context)
        db.index_file(doc(tmp_path, "旅行\n" * 75, "other.csv"), source_id="decoy", timestamp=1)
        hard = {"exclude_attrs": {"mb.source": ["hidden"]}}
        common = dict(image=ref, limit=2, mode="exact", filter=hard, association_window=30)
        small = db.search(**common, pool=2)
        full = db.search(**common, pool=300)
        assert ids(small) == ids(full) == ["seed", "travel"]
        assert hard == {"exclude_attrs": {"mb.source": ["hidden"]}}
        a, b = small["hits"][1], full["hits"][1]
        assert "cross" not in a["evidence"] and "cross" in b["evidence"]
        proof = a["evidence"]["association"]
        assert proof["base_score"] == pytest.approx(0.5)
        assert proof["base_score"] + proof["boost"] == pytest.approx(b["score"])
        assert proof["via_name"] == log.name and proof["via_source"] == "seed"
        assert proof["channel"] == "cross" and proof["delta_seconds"] == 0
        assert ids(db.search(**common, source_id="seed")) == ["seed"]
        validate(small)


@pytest.mark.parametrize("field", ["clues", "tags"])
def test_shared_labels_and_caller_alternatives_both_apply_before_top_k(tmp_path, field):
    ref = picture(tmp_path)
    with MediaDB(vision=Scene()) as db:
        rows = [
            dict(source_id="seed", text="火箭", timestamp=99, **{field: ["甲", "远航"]}),
            dict(source_id="linked", text="旅行", timestamp=1, **{field: ["乙", "远航"]}),
            dict(source_id="blocked", text="火箭", timestamp=999, **{field: ["丙", "远航"]}),
        ]
        rows.extend(dict(source_id=f"noise{i}", text="旅行", timestamp=100+i,
                         **{field: ["乙", "其他"]}) for i in range(160))
        db.index_notes(rows)
        hard = {"any_" + field: ["甲", "乙"]}
        before = json.loads(json.dumps(hard))
        args = dict(image=ref, limit=2, filter=hard, channel="text", mode="exact")
        assert "linked" not in ids(db.search(**args))
        result = db.search(**args, associate=True)
        assert ids(result) == ["seed", "linked"]
        proof = result["hits"][1]["evidence"]["association"]
        assert proof["shared_" + field] == ["远航"] and result["stats"]["associated"] == 1
        assert hard == before
        validate(result)


def test_prefer_labeled_near_tie_and_escape_private_html(tmp_path):
    ref = picture(tmp_path)
    label = "<script>alert(1)</script>"
    with MediaDB(vision=Scene()) as db:
        db.index_file(doc(tmp_path, "火箭", "plain.txt"), source_id="first", timestamp=900)
        db.index_file(doc(tmp_path, "火箭", "a & b.txt"), source_id="field", timestamp=800, clues=[label])
        db.index_file(doc(tmp_path, "交接单", "ticket.txt"), source_id="ticket", timestamp=805, clues=[label])
        result = db.search(image=ref, channel="text", association_window=10)
        assert ids(result) == ["first", "field", "ticket"]
        proof = result["hits"][2]["evidence"]["association"]
        assert proof["via_source"] == "field" and proof["shared_clues"] == [label]
        html = db.write_html(result, tmp_path / "private.html").read_text(encoding="utf8")
        assert label not in html and "&lt;script&gt;" in html and "a &amp; b.txt" in html
        assert "data:image/jpeg;base64," not in html
        validate(result)


def test_fusion_offset_cannot_promote_a_weak_match_to_association_seed(tmp_path, monkeypatch):
    class WeakScene(Scene):
        def encode_text(self, text):
            return [0.30, 0, 0.954] if "火箭" in text else [0, 0, 1]
    with MediaDB(vision=WeakScene()) as db:
        db.index_notes([dict(source_id="near", text="火箭", clues=["项目"]),
                        dict(source_id="other", text="讲座", clues=["项目"])])
        monkeypatch.setattr(db._cross, "calibrate", lambda v: (v, 0.11))
        result = db.search(image=picture(tmp_path), association_window=20)
        assert result["stats"]["cross_shift"] == 0.11
        assert not result["stats"]["associated"]
        assert all("association" not in h["evidence"] for h in result["hits"])


def test_bounded_associations_are_explained_filtered_and_optional(tmp_path):
    ref = picture(tmp_path)
    with MediaDB(vision=Scene(), cache_bytes=1 << 20) as db:
        def add(key, ts, clues=(), tags=(), tenant="A"):
            p = ref if key == "photo" else doc(tmp_path, "订票和行程", key + ".md")
            db.index_file(p, source_id=key, timestamp=ts, clues=clues, tags=tags, attrs={"tenant": tenant})
        add("photo", 100, ["发射", "小李"], ["任务"])
        add("trip", 110, ["小李"], ["任务"])
        add("time", 90)
        add("far", 89)
        add("blocked", 100, ["小李"], ["任务"], "B")
        add("chain", 121, ["未命中"])
        hard = {"attrs": {"tenant": "A"}}
        normal = db.search(image=ref, filter=hard)
        assert normal["stats"]["plan"] == "fusion"
        assert all("association" not in row["evidence"] for row in normal["hits"])
        result = db.search(image=ref, associate=True, filter=hard, limit=2, pool=2)
        assert ids(result) == ["photo", "trip"]
        hit = result["hits"][1]
        proof = hit["evidence"]["association"]
        assert proof["via"] == result["hits"][0]["id"] and proof["via_source"] == "photo"
        assert proof["shared_clues"] == ["小李"] and proof["shared_tags"] == ["任务"]
        assert proof["delta_seconds"] == 10 and not proof["within_window"]
        assert result["stats"]["associated"] == 1
        timed = db.search(image=ref, association_window=10, filter=hard)
        linked = {h["source"]["id"] for h in timed["hits"] if "association" in h["evidence"]}
        assert linked == {"trip", "time"} and "blocked" not in ids(timed)
        assert not timed["stats"]["cache_hit"]
        assert db.search(image=ref, association_window=10, filter=hard)["stats"]["cache_hit"]
        assert db.search(image=ref, association_window=10, filter={**hard, "until": 100})["stats"]["associated"] == 0
        result = db.search(image=ref, association_window=30, filter={**hard, "any_clues": ["发射"]})
        assert ids(result) == ["photo"]
        validate(timed)
        batch = db.search(image=ref, association_window=10, explain=False, include_text=False)
        assert all("text" not in h and "evidence" not in h for h in batch["hits"])
        validate(batch)


def test_explicit_legacy_upgrade_without_sources_and_after_failure(tmp_path):
    root = tmp_path / "legacy"
    ref = picture(tmp_path)
    path = doc(tmp_path, "日记|火箭发射")
    with MediaDB(root, vision=Scene(), cross_modal=False) as db:
        db.index_file(path, source_id="source")
        old = db.search("火箭")["hits"][0]["id"]
        db.checkpoint()
    path.unlink()
    with MediaDB(root, vision=Scene(), cache_bytes=1 << 20) as db:
        assert db.stats()["can_upgrade"]
        assert db.search(image=ref)["stats"]["can_upgrade"]
        with pytest.raises(ValueError, match="upgrade"):
            db.search(image=ref, channel="text")
        assert db.enable_cross_modal() == {"upgraded": True, "windows": 2}
        assert not db.enable_cross_modal()["upgraded"]
        assert db.search(image=ref)["hits"][0]["id"] == old
    assert read_settings(root)["schema"] == 2
    with pytest.raises(MemoryDBError, match="mismatch"):
        MediaDB(root, vision=Scene(), cross_modal=False)
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["cross"]["snapshot_loaded"]
        assert ids(db.search(image=ref)) == ["source"]
        assert db.delete("source")
    (root / "cross.mbdb" / "memory.wal").unlink()
    with pytest.raises(MemoryDBError, match="missing"):
        MediaDB(root, vision=Scene())


def test_partial_upgrade_can_be_retried_without_losing_text(tmp_path, monkeypatch):
    root = tmp_path / "legacy"
    p = doc(tmp_path, "火箭|发射")
    with MediaDB(root, vision=Scene(), cross_modal=False) as db:
        db.index_file(p)
    from memorybatter._cross import CrossIndex
    add = CrossIndex.add_many
    def broken(self, rows, counts):
        add(self, rows, counts)
        raise RuntimeError("interrupted after cross commit")
    with MediaDB(root, vision=Scene()) as db:
        monkeypatch.setattr(CrossIndex, "add_many", broken)
        with pytest.raises(RuntimeError, match="interrupted"):
            db.enable_cross_modal()
        assert read_settings(root)["schema"] == 1 and db.search("火箭")["hits"]
    monkeypatch.setattr(CrossIndex, "add_many", add)
    with MediaDB(root, vision=Scene(), cross_modal=True) as db:
        assert db.stats()["cross"]["live"] == 2
        assert db.stats()["cross"]["tombstones"] == 0
        assert db.stats()["text"]["live"] == 1
        assert db.search(image=picture(tmp_path))["hits"][0]["text"] == "火箭|发射"


def test_cross_write_rollback_preserves_active_generation(tmp_path, monkeypatch):
    path = doc(tmp_path, "旧正文")
    root = tmp_path / "db"
    with MediaDB(root, vision=Scene()) as db:
        db.index_file(path, source_id="a")
        before = db.source("a")
        actual = db._cross.native.apply
        def broken(**kwargs):
            value = actual(**kwargs)
            if kwargs.get("upsert"):
                raise RuntimeError("failure after passage write")
            return value
        monkeypatch.setattr(db._cross.native, "apply", broken)
        path.write_text("火箭|" * 180, encoding="utf8")
        with pytest.raises(RuntimeError, match="passage write"):
            db.index_file(path, source_id="a")
        assert db.source("a") == before
        assert db.stats()["cross"]["live"] == 1
        assert not db._catalog.execute("SELECT * FROM cross_extra").fetchall()
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["recovered"] == 0
        assert db.search(image=picture(tmp_path))["hits"][0]["text"] == "旧正文"


def test_invalid_cross_queries_and_unavailable_encoders(tmp_path):
    ref = picture(tmp_path)
    for vision in ("pixels", None):
        with pytest.raises(ValueError, match="vision"):
            MediaDB(vision=vision, cross_modal=True)
        with MediaDB(vision=vision) as db:
            with pytest.raises(ValueError):
                db.search(image=ref, channel="text")
            with pytest.raises(ValueError):
                db.enable_cross_modal()
    with MediaDB(vision=Scene()) as db:
        for args in [dict(channel="cross"), dict(associate=True), dict(association_window=-1, image=ref),
                     dict(association_window=True, image=ref), dict(channel="visual", image=ref, associate=True),
                     dict(visual_vector=[0] * 18, channel="text"),
                     dict(visual_vector=[float("nan")] * 18, channel="text"),
                     dict(visual_vector=[1, 2, 3], channel="cross"),
                     dict(image=ref, channel="cross", feedback={"positive": ["x"]}),
                     dict(image=ref, channel="text", filter={"ids": ["x#2"]})]:
            with pytest.raises(ValueError):
                db.search(**args)


@pytest.mark.parametrize("phase", ["unpublished", "published", "upgrade"])
def test_recover_process_exit_during_cross_index_writes(tmp_path, phase):
    root = tmp_path / "db"
    source = doc(tmp_path, "原文|咖啡")
    with MediaDB(root, vision=Scene(), cross_modal=phase != "upgrade") as db:
        db.index_file(source, source_id="x")
        db.checkpoint()
    source.write_text("新版本|火箭|升空", encoding="utf8")
    script = """
import os,sys
from test_cross_modal import Scene
from memorybatter import MediaDB
from memorybatter._cross import CrossIndex
db=MediaDB(sys.argv[1],vision=Scene())
real=CrossIndex.add_many
def interrupt(*args, **kwargs):
    real(*args, **kwargs)
    os._exit(61)
if sys.argv[3]=='published':
    db._reclaim=lambda: os._exit(61)
else:
    CrossIndex.add_many=interrupt
if sys.argv[3]=='upgrade':
    db.enable_cross_modal()
else:
    db.index_file(sys.argv[2],source_id="x")
"""
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tests), str(tests.parent)]))
    p = subprocess.run([sys.executable, "-c", script, root, source, phase], env=env, timeout=60)
    assert p.returncode == 61
    with MediaDB(root, vision=Scene()) as db:
        if phase == "upgrade":
            assert db.stats()["can_upgrade"]
            assert db.enable_cross_modal()["windows"] == 2
        else:
            assert db.stats()["recovered"] == 1
        hit = db.search(image=picture(tmp_path), channel="text")["hits"][0]
        assert hit["text"] == ("新版本|火箭|升空" if phase == "published" else "原文|咖啡")
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["recovered"] == 0
        assert db.stats()["cross"]["live"] == (3 if phase == "published" else 2)
        db.delete("x")
        assert db.stats()["cross"]["live"] == 0


@pytest.fixture(scope="module")
def clip():
    for name in ("tokenizers", "onnxruntime", "PIL", "numpy"):
        pytest.importorskip(name)
    if not (vision_directory() / "tokenizer.json").is_file():
        pytest.skip("Requires the prepared local CLIP weights")
    return VisionEncoder()


def test_clip_long_text_not_truncated_and_unicode_offsets(tmp_path, clip):
    import numpy as np
    samples = [" \r\n", "字母Ａ，aB词 mixed case 。", "长篇论文。" * 83 + "尾句：火箭🚀"]
    windows = list(clip.encode_passages(samples))
    assert windows[0][0] == 1 and windows[0][1:3] == (0, len(samples[1]))
    tail = [v for v in windows if v[0] == 2]
    assert tail[0][1] == 0 and tail[-1][2] == len(samples[2])
    assert all(a[2] > b[1] > a[1] for a, b in zip(tail, tail[1:]))
    assert all(len(v) == clip.dimension and np.linalg.norm(v) == pytest.approx(1, abs=1e-5)
               for _, _, _, v in windows)
    with pytest.raises(TypeError):
        list(clip.encode_passages("字符串"))
    with pytest.raises(ValueError):
        list(clip.encode_passages(["x" * 16385]))


def test_clip_passages_reproduce_across_independent_writes_batches_and_upgrade(tmp_path, clip):
    texts = ["火箭点火升空，发射台上烟雾弥漫。", "一只猫在树枝上打盹。", "咖啡杯。", "红色的画布。"]
    rows = [dict(source_id=str(i), text=t, timestamp=1) for i, t in enumerate(texts)]
    encoded = list(clip.encode_passages(texts))
    assert clip.passage_batch_size == 1
    assert len(encoded) == len(texts)
    for i, start, end, vector in encoded:
        assert list(clip.encode_passages([texts[i]])) == [(0, start, end, vector)]
    # Throughput mode remains usable with different lengths, padding and a short tail.
    fast = VisionEncoder(passage_batch_size=3)
    assert [p[:3] for p in fast.encode_passages(texts)] == [p[:3] for p in encoded]
    ref = picture(tmp_path)
    answers = []
    for mode in ("single", "bulk", "upgrade"):
        root = tmp_path / mode
        with MediaDB(root, vision=clip, cross_modal=mode != "upgrade") as db:
            if mode == "single":
                for row in rows:
                    db.index_note(**row)
            else:
                db.index_notes(rows)
        with MediaDB(root, vision=clip) as db:
            if mode == "upgrade":
                assert db.enable_cross_modal()["upgraded"]
            ranked = db.search(image=ref, channel="text", limit=len(rows))["hits"]
            assert len(ranked) == len(rows)
            answers.append([(h["source"]["id"], h["score"]) for h in ranked])
    assert answers[0] == answers[1] == answers[2]


def test_clip_reference_returns_text_only_sources_and_late_hit(tmp_path, clip):
    skimage = pytest.importorskip("skimage")
    data = Path(skimage.__file__).resolve().parent / "data"
    if not all((data / key).is_file() for key in ("rocket.jpg", "chelsea.png", "coffee.png")):
        pytest.skip("Image samples unavailable")
    with MediaDB(vision=clip) as db:
        db.index_file(doc(tmp_path, "开会讨论明年的采购计划。" * 32 + "火箭从发射台升空，尾部喷出火焰和浓烟。"),
                      source_id="report")
        db.index_file(doc(tmp_path, "猫咪凑近镜头，胡须清晰可见。", "2.txt"), source_id="cat")
        db.index_file(doc(tmp_path, "咖啡杯和勺子摆在桌上。\n", "3.csv"), source_id="cup")
        assert db.stats()["images"] == 0
        for file, key in (("rocket.jpg", "report"), ("chelsea.png", "cat"), ("coffee.png", "cup")):
            result = db.search(image=data / file, limit=1)
            assert ids(result) == [key]
            if key == "report":
                first = result["hits"][0]
                span = first["evidence"]["cross"]
                assert span["start"] > 128
                assert "火箭" in first["text"][span["start"]:span["end"]]
            validate(result)


def test_media_cli_upgrade_and_cross_options(tmp_path, clip):
    import json
    from memorybatter.media import _parser, run
    root = tmp_path / "clip"
    source = doc(tmp_path, "鲜红色的背景")
    ref = picture(tmp_path)
    def call(*args):
        return run(_parser().parse_args(["--db", str(root), *map(str, args)]))
    call("ingest", source, "--vision", "clip", "--no-cross-modal")
    assert call("stats")["can_upgrade"]
    assert call("upgrade") == {"upgraded": True, "windows": 1}
    assert not call("upgrade")["upgraded"]
    assert call("search", "--channel", "text", "--image", ref)["stats"]["plan"] == "cross"
    opts = {"channel": "cross", "image": str(ref), "associate": True}
    path = tmp_path / "options.json"
    path.write_text(json.dumps(opts), encoding="utf8")
    answer = call("search", "--options", path, "--association-window", 90, "--html", tmp_path / "out.html")
    assert answer["stats"]["plan"] == "association" and answer["hits"][0]["text"] == "鲜红色的背景"
    validate(answer)
    assert "data:image/jpeg;base64," not in (tmp_path / "out.html").read_text(encoding="utf8")
    with pytest.raises(ValueError, match="--show-reference"):
        call("search", "--options", path, "--show-reference")
    target = tmp_path / "report.html"
    call("search", "--options", path, "--html", target, "--show-reference", "--raw-cross")
    assert "data:image/jpeg;base64," in target.read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        call("search", "--options", path, "--html", target, "--show-reference")


def test_notes_mix_with_files_survive_backfill_and_keep_source_identity(tmp_path):
    root = tmp_path / "mixed"
    ref = picture(tmp_path)
    with MediaDB(root, vision=Scene(), cross_modal=False) as db:
        db.index_note("路上所见|火箭发射", source_id="event", title="日志", clues=["现场"], timestamp=600)
        db.index_file(doc(tmp_path, "交通安排"), source_id="transport", clues=["现场"], timestamp=608)
        before = db.search("发射", kind="note")["hits"][0]
        assert db.enable_cross_modal()["windows"] == 3
        db.checkpoint()
    with MediaDB(root, vision=Scene()) as db:
        assert db.read_note("event") == "路上所见|火箭发射"
        result = db.search(image=ref, channel="text", associate=True, association_window=10)
        assert ids(result) == ["event", "transport"]
        seed, travel = result["hits"]
        assert seed["id"] == before["id"] and seed["source"]["path"] is None
        assert seed["evidence"]["cross"]["start"] == 5
        assert travel["evidence"]["association"]["via_name"] == "日志"
        assert ids(db.search(image=ref, kind="note")) == ["event"]
        assert ids(db.search(image=ref, kind="text")) == ["transport"]
        validate(result)
        assert db.delete("event") and db.stats()["cross"]["live"] == 1


def test_real_clip_matches_inline_notes_office_and_timed_captions(tmp_path, clip):
    skimage = pytest.importorskip("skimage")
    docx = pytest.importorskip("docx")
    xlsx = pytest.importorskip("openpyxl")
    pptx = pytest.importorskip("pptx")
    pytest.importorskip("defusedxml")
    from test_media_formats import _movie
    data = Path(skimage.__file__).resolve().parent / "data"
    paths = ["rocket.jpg", "coffee.png", "chelsea.png", "astronaut.png", "coins.png"]
    if not all((data / key).is_file() for key in paths):
        pytest.skip("Image samples unavailable")
    document = docx.Document()
    document.add_paragraph("复核流程")
    document.add_paragraph("一杯咖啡放在碟子上，旁边是勺子。")
    document.save(tmp_path / "a.docx")
    workbook = xlsx.Workbook()
    workbook.active.title = "记录"
    workbook.active["B8"] = "小猫凑近镜头看过来，胡须清晰可见。"
    workbook.save(tmp_path / "b.xlsx")
    deck = pptx.Presentation()
    for title in ("旅费报销", "一位女宇航员身着航天服，身旁放着头盔。"):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = title
    deck.save(tmp_path / "c.pptx")
    sidecar = doc(tmp_path, "1\n00:00:01,250 --> 00:00:02,700\n收藏的硬币一枚枚排成好几行。", "d.srt")
    video = _movie(tmp_path / "d.mkv", sidecar)
    with MediaDB(tmp_path / "m", vision=clip) as db:
        db.index_note("火箭从发射架升空，尾焰明亮。", source_id="log", title="第一天")
        for file in ("a.docx", "b.xlsx", "c.pptx"):
            db.index_file(tmp_path / file, source_id=file)
        db.index_file(video, source_id="d.mkv", subtitle_track=0)
        vectors = [db.image_vector(data / f) for f in paths]
        answers = db.search_vectors(vectors, channel="text", limit=1)
        expected = [("log", "line", 1), ("a.docx", "paragraph", 2), ("b.xlsx", "row", 8),
                    ("c.pptx", "slide", 2), ("d.mkv", "start_ms", 1250)]
        for answer, (source_id, key, value) in zip(answers, expected, strict=True):
            hit = answer["hits"][0]
            assert hit["source"]["id"] == source_id
            assert hit["location"][key] == value and "cross" in hit["evidence"]
            validate(answer)
        assert not db.search(visual_vector=vectors[-1], channel="text", kind="video", until_ms=1250)["hits"]
        assert ids(db.search(visual_vector=vectors[-1], channel="text", kind="video", start_ms=1250)) == ["d.mkv"]


def test_real_clip_resolves_pdf_page_and_audio_sidecar_by_image(tmp_path, clip):
    import wave
    skimage = pytest.importorskip("skimage")
    pytest.importorskip("pypdfium2")
    from test_media_formats import _chinese_cid_pdf
    data = Path(skimage.__file__).resolve().parent / "data"
    if not all((data / key).is_file() for key in ("moon.png", "motorcycle_left.png")):
        pytest.skip("Image samples unavailable")
    source = _chinese_cid_pdf(tmp_path / "p.pdf")
    sound = tmp_path / "r.wav"
    with wave.open(str(sound), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(bytes(8000 * 2 * 5))
    sidecar = doc(tmp_path, "1\n00:00:00,000 --> 00:00:01,498\n今天忙于支付房租。\n\n"
                  "2\n00:00:02,300 --> 00:00:03,712\n摩托车的两个轮子和发动机清晰可见。", "r.srt")
    root = tmp_path / "media"
    with MediaDB(root, vision=clip) as db:
        db.index_file(source, source_id="pages")
        db.index_file(sound, source_id="recording", subtitles=sidecar)
        db.index_note("这块石头的颜色像蓝色宝石。", source_id="other")
        db.checkpoint()
    with MediaDB(root, vision=clip) as db:
        page = db.search(image=data / "moon.png", channel="text", limit=1)
        sound = db.search(image=data / "motorcycle_left.png", channel="text", limit=1)
        assert ids(page) == ["pages"] and page["hits"][0]["location"]["page"] == 2
        assert ids(sound) == ["recording"] and sound["hits"][0]["location"]["start_ms"] == 2300
        assert sound["hits"][0]["location"]["origin"] == "subtitle"
        validate(page)
        validate(sound)


def test_bulk_notes_preserve_order_and_window_ownership(tmp_path):
    root = tmp_path / "notes"
    rows = [dict(source_id=str(i), text=f"段落{i}|旅行|咖啡", timestamp=100 + i) for i in range(270)]
    rows[0]["text"] = "火箭发射|第一天"
    ref = picture(tmp_path)
    with MediaDB(root, vision=Scene(), encoder=UnrelatedTextSpace()) as db:
        assert db.index_notes([])["indexed"] == 0
        with pytest.raises(ValueError, match="only once"):
            db.index_notes([rows[0], rows[0]])
        with pytest.raises(ValueError, match="1024"):
            db.index_notes(dict(text="小记", source_id=str(i)) for i in range(1025))
        assert db.stats()["sources"] == 0
        summary = db.index_notes(iter(rows), batch_size=100)
        assert summary["indexed"] == 270 and summary["unchanged"] == 0
        assert [s["id"] for s in summary["sources"]] == [str(i) for i in range(270)]
        assert db.stats()["cross"]["live"] == 809 and db.stats()["parts"] == 270
        assert db.index_notes(rows)["unchanged"] == len(rows)
        assert ids(db.search(image=ref, limit=1)) == ["0"]
        rows[0]["text"], rows[269]["text"] = "旅程", "火箭升空|第二天"
        update = db.index_notes(rows)
        assert update["indexed"] == 2 and update["unchanged"] == 268
        assert db.stats()["cross"]["live"] == 807
        assert ids(db.search(image=ref, limit=1)) == ["269"]
        db.delete("100")
        assert db.stats()["cross"]["live"] == 804
        db.checkpoint()
    with MediaDB(root, vision=Scene(), encoder=UnrelatedTextSpace()) as db:
        assert db.read_note("269") == rows[269]["text"] and not db.read_note("100")
        assert db.stats()["notes"] == 269 and db.stats()["cross"]["live"] == 804
        assert ids(db.search(image=ref, limit=1)) == ["269"]


@pytest.mark.parametrize("phase", ["write", "transaction", "published"])
def test_bulk_note_process_exit_is_all_or_nothing(tmp_path, phase):
    root = tmp_path / "notes"
    with MediaDB(root, vision=Scene()) as db:
        db.index_notes([dict(source_id=str(i), text=f"旧版本{i}|原文") for i in range(3)])
        db.checkpoint()
    script = """
import os,sys
from test_cross_modal import Scene
from memorybatter import MediaDB
db=MediaDB(sys.argv[1], vision=Scene())
def crash(*args):
    os._exit(73)
if sys.argv[2]=='published':
    db._reclaim=crash
else:
    name='record' if sys.argv[2]=='transaction' else 'add_many'
    real=getattr(db._cross, name)
    calls=0
    def interrupt(*args):
        global calls
        real(*args)
        calls+=1
        if calls==2:
            crash()
    setattr(db._cross, name, interrupt)
db.index_notes([dict(source_id=str(i),text=f"新版本{i}|火箭|升空") for i in range(4)],batch_size=2)
"""
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tests), str(tests.parent)]))
    p = subprocess.run([sys.executable, "-c", script, root, phase], env=env, timeout=60)
    assert p.returncode == 73
    committed = phase == "published"
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["recovered"] == (3 if committed else 4)
        assert db.stats()["notes"] == (4 if committed else 3)
        assert db.stats()["cross"]["live"] == (12 if committed else 6)
        for i in range(3):
            assert db.read_note(str(i)) == (f"新版本{i}|火箭|升空" if committed else f"旧版本{i}|原文")
        assert db.read_note("3") == ("新版本3|火箭|升空" if committed else None)
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["recovered"] == 0


def test_legacy_backfill_spans_multiple_note_groups_and_batch_boundaries(tmp_path):
    root = tmp_path / "backfill"
    with MediaDB(root, vision=Scene(), cross_modal=False) as db:
        db.index_notes(dict(source_id=str(i), text=f"备忘{i}|正文|项目") for i in range(280))
    with MediaDB(root, vision=Scene()) as db:
        assert db.enable_cross_modal() == {"upgraded": True, "windows": 840}
        assert db.read_note("279") == "备忘279|正文|项目"
        db.delete("132")
        assert db.stats()["cross"]["live"] == 837
    with MediaDB(root, vision=Scene()) as db:
        assert db.stats()["notes"] == 279
        assert not db.read_note("132")
        assert db.search(image=picture(tmp_path), source_id="279")["hits"][0]["text"] == "备忘279|正文|项目"


def test_text_only_output_uses_photo_context_without_returning_photo_or_skipping_filters(tmp_path):
    ref = picture(tmp_path)
    with MediaDB(vision=Scene(), cache_bytes=1 << 20) as db:
        db.index_file(ref, source_id="photo", clues=["远航计划"], tags=["观察组"],
                      attrs={"owner": "alice"}, timestamp=100)
        db.index_notes([
            dict(source_id="trip", text="确认明早的车票。", timestamp=105, clues=["远航计划"], tags=["观察组"],
                 attrs={"owner": "alice"}),
            dict(source_id="elsewhere", text="旅行", timestamp=2000, attrs={"owner": "alice"}),
            dict(source_id="other", text="报销申请。", clues=["远航计划"], attrs={"owner": "bob"}, timestamp=105),
        ])
        args = dict(image=ref, channel="text", filter={"attrs": {"owner": "alice"}})
        assert ids(db.search(**args))[0] == "elsewhere"
        expanded = db.search(**args, association_window=40)
        assert ids(expanded) == ["trip", "elsewhere"]
        assert expanded["stats"]["visual_seed_only"] and "visual" in expanded["stats"]["channels"]
        proof = expanded["hits"][0]["evidence"]["association"]
        assert proof["via_source"] == "photo" and proof["channel"] == "visual"
        assert proof["seed_score"] > expanded["hits"][0]["score"] > proof["base_score"]
        assert "visual" not in expanded["hits"][0]["evidence"]
        assert db.search(**args, association_window=40)["stats"]["cache_hit"]
        validate(expanded)
        # Strict query conditions govern seeds and targets alike.
        scoped = db.search(**args, kind="note", association_window=40)
        assert "visual" not in scoped["stats"]["channels"]
        assert scoped["stats"]["associated"] == 0 and ids(scoped)[0] == "elsewhere"
        restricted = db.search(image=ref, channel="text", association_window=40,
                               filter={"attrs": {"owner": "bob"}})
        assert ids(restricted) == ["other"] and restricted["stats"]["associated"] == 0
        validate(restricted)
