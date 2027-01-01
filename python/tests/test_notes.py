# SPDX-License-Identifier: GPL-3.0-only
"""Inline memories use the same retrieval, durability and evidence paths as files."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from memorybatter import MediaDB, MemoryDBError
from memorybatter._media_store import read_settings


def test_inline_note_reassembles_exactly_and_replaces_without_moving_event(tmp_path):
    root = tmp_path / "notes"
    text = "  城市漫步\r\n" + "\t  " * 52 + "🛰️ 经过了望远镜展厅，天色已晚。\n\n最后一个站点是咖啡馆。  "
    args = dict(source_id="entry", title="旅程", attrs={"city": "上海"}, tags=["档案"], clues=["小王"],
                batch_size=2, chunk_size=19, overlap=8)
    with MediaDB(root, vision=None, cache_bytes=1 << 20) as db:
        item = db.index_note(text, **args, timestamp=50)
        assert item["parts"] > 8 and item["path"] is None and item["kind"] == "note"
        assert db.index_note(text, **args)["unchanged"]
        assert db.stats()["notes"] == db.stats()["sources"] == 1 and db.stats()["files"] == 0
        assert db.read_note("entry") == text and db.read_note("absent") is None
        hit = db.search("望远镜", kind="note", filter={"from": 49, "until": 51, "all_clues": ["小王"],
                                                     "attrs": {"city": "上海"}})["hits"][0]
        loc = hit["location"]
        assert loc["origin"] == "note" and hit["source"]["name"] == "旅程"
        assert hit["text"] == text[loc["char_start"]:loc["char_end"]]
        assert db.preview(hit) is None
        db.checkpoint()
    with MediaDB(root, vision=None) as db:
        assert db.read_note("entry") == text
        changed = db.index_note("改签返程车票", **args)
        assert not changed["unchanged"] and changed["timestamp"] == 50
        assert db.read_note("entry") == "改签返程车票" and db.stats()["parts"] == 1
        assert db.index_note("改签返程车票", **args, timestamp=51)["timestamp"] == 51
        assert not db.search(kind="note", filter={"until": 51})["hits"]
        assert db.delete("entry")
        assert db.read_note("entry") is None
        db.compact()
    with MediaDB(root, vision=None) as db:
        assert db.stats()["notes"] == db.stats()["parts"] == 0
        db.index_note("又一份记录", source_id="new")
        assert db.stats()["sources"] == 1


def test_notes_do_not_open_paths_and_cannot_overwrite_file_ids(tmp_path):
    path = tmp_path / "document.md"
    path.write_text("文件正文", encoding="utf8")
    with MediaDB() as db:
        db.index_file(path, source_id="file")
        with pytest.raises(ValueError, match="different source_id"):
            db.index_note("test", source_id="file")
        with pytest.raises(ValueError, match="inline note"):
            db.read_note("file")
        db.index_note("<script>内容</script>", source_id="note", title="javascript:alert(1) & <img>")
        with pytest.raises(ValueError, match="different source_id"):
            db.index_file(path, source_id="note", force=True)
        assert db.read_note("note") == "<script>内容</script>"
        assert db.source("file")["path"] == str(path.resolve())
        assert db.stats()["files"] == db.stats()["notes"] == 1 and db.stats()["sources"] == 2
        result = db.search(kind="note")
        page = db.write_html(result, tmp_path / "private.html").read_text(encoding="utf8")
        assert "&lt;script&gt;" in page and "&lt;img&gt;" in page
        assert "<script>" not in page and "<a href" not in page and "file:///" not in page
        assert "<details>" in page and "笔记" in page
        result["hits"][0]["source"]["path"] = str(path)
        with pytest.raises(ValueError, match="path"):
            db.write_html(result, tmp_path / "invalid.html")
        mixed = db.write_html(db.search(), tmp_path / "both.html").read_text(encoding="utf8")
        assert mixed.count("<a href") == 1 and path.as_uri() in mixed
        assert db.delete("file") and path.is_file()
        assert db.stats()["sources"] == db.stats()["notes"] == 1


def test_invalid_note_never_publishes_a_schema_change(tmp_path, monkeypatch):
    root = tmp_path / "db"
    with MediaDB(root) as db:
        for body, opts in [("", {}), ("空\0白", {}), ("内容", {"title": "a\nb"}), ("内容", {"title": " "}),
                           ("内容", {"attrs": {"mb.source": "x"}}), ("内容", {"timestamp": True})]:
            with pytest.raises(ValueError):
                db.index_note(body, source_id="a", **opts)
        with pytest.raises(MemoryDBError):
            db.index_note("正文", source_id="a", importance=12)
        assert "notes" not in db.stats()["models"] and "notes" not in read_settings(root)
        db.index_note("已发布", source_id="a")
        original = db._text.apply
        def fail(**kwargs):
            value = original(**kwargs)
            if kwargs.get("upsert"):
                raise RuntimeError("fault")
            return value
        monkeypatch.setattr(db._text, "apply", fail)
        with pytest.raises(RuntimeError, match="fault"):
            db.index_note("未提交的长文。" * 200, source_id="a", batch_size=1)
        assert db.read_note("a") == "已发布" and db.stats()["notes"] == 1
    with MediaDB(root) as db:
        assert db.read_note("a") == "已发布" and db.stats()["parts"] == 1


def test_cli_notes_from_utf8_stdin_without_trimming(tmp_path):
    body = "中文原样保留\r\n还有第二行 🛰️\n"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    def run(*args, data=None):
        result = subprocess.run([sys.executable, "-m", "memorybatter", "media", "--db", str(tmp_path / "db"),
                                 *args], env=env, input=data, stdout=subprocess.PIPE, check=True, timeout=30)
        return json.loads(result.stdout)["result"]
    loaded = run("note", "-", "--source-id", "memo", "--title", "记录", "--tag", "旅行", "--vision", "none",
                 "--clue", "远航", "--clue", "小王", "--timestamp", "5", "--checkpoint", data=body.encode("utf-8-sig"))
    assert loaded["kind"] == "note" and loaded["timestamp"] == 5
    assert run("read-note", "memo") == body
    assert run("search", "第二行", "--kind", "note", "--tag", "旅行")["hits"][0]["text"] == body
    query = tmp_path / "filter.json"
    query.write_text(json.dumps({"filter": {"clue_groups": [["远航", "出发"]]}}), encoding="utf8")
    hits = run("search", "--options", str(query), "--clue-group", "小王", "小李",
               "--tag-group", "旅行", "计划")["hits"]
    assert [h["text"] for h in hits] == [body]
    assert not run("search", "--clue-group", "小李", "小吴", "--clue-group", "远航")["hits"]
    assert not run("search", "--options", str(query), "--clue-group", "小李")["hits"]
    assert run("delete", "memo") == {"removed": True}
    assert run("read-note", "memo") is None
