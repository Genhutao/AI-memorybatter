import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def invoke(tmp_path, *args, stdin=None, expect=0):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONUTF8="1")
    p = subprocess.run([sys.executable, "-m", "memorybatter", "--db", tmp_path / "私有记忆",
                        "--dim", "2", "--flat", *args],
                       cwd=tmp_path, input=stdin, capture_output=True, env=env)
    assert p.returncode == expect, p.stderr.decode("utf-8")
    return json.loads(p.stdout if expect == 0 else p.stderr)


def test_cli_import_filter_and_read(tmp_path):
    assert not invoke(tmp_path, "stats", expect=1)["ok"]
    assert not (tmp_path / "私有记忆").exists()
    docs = [{"id": "m1", "text": "项目会议", "tags": ["邮件"], "clues": ["小林", "青鸟"],
             "vector": [1, 0], "timestamp": 11}, {"id": "m2", "timestamp": 10, "vector": [0, 1]}]
    src = tmp_path / "记忆库.jsonl"
    src.write_text("\n\n".join(json.dumps(row, ensure_ascii=False) for row in docs), encoding="utf-8-sig")
    result = invoke(tmp_path, "ingest", src, "--checkpoint", "--batch-size", "1")
    assert result["result"] == {"records": 2, "batches": 2, "version": 2, "live": 2}
    assert invoke(tmp_path, "stats")["result"]["snapshot_loaded"] is True
    options = tmp_path / "query.json"
    options.write_text('{"vector":[1,0],"limit":1}', encoding="utf-8")
    result = invoke(tmp_path, "search", "会议", "--options", options, "--tag", "邮件",
                    "--require-clue", "青鸟", "--from", "11", "--until", "12", "--clue", "小林")
    hit, = result["result"]["hits"]
    assert hit["id"] == "m1" and hit["evidence"]["semantic"] == 1
    assert invoke(tmp_path, "get", "m2")["result"]["timestamp"] == 10
    assert invoke(tmp_path, "search", "--from", "100")["result"]["hits"] == []


def test_cli_error_reports_partial_import_count(tmp_path):
    failed = invoke(tmp_path, "ingest", "-", "--batch-size", "2",
                    stdin=b'{"id":"a"}\n{"id":"b"}\n{"id":"c"}\nnot-json\n', expect=1)
    assert "line 4" in failed["error"] and failed["committed"] == {"records": 2, "batches": 1}
    assert invoke(tmp_path, "stats")["result"]["live"] == 2
    assert invoke(tmp_path, "get", "c")["result"] is None
