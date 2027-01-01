"""Exercise the actual ZIP and wheel in disposable directories with no network."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_build_paths(data, filename):
    lowered = data.lower()
    for directory in (Path.home(), ROOT):
        for name in (str(directory), directory.as_posix()):
            for encoding in ("utf-8", "utf-16-le"):
                check(name.encode(encoding).lower() not in lowered,
                      f"local build path in {filename}")


def verify(semantic: bool, media: bool = False):
    checksums = (DIST / "SHA256SUMS.txt").read_text("ascii").splitlines()
    artifacts = {}
    for line in checksums:
        digest, filename = line.split("  ", 1)
        path = DIST / filename
        check(path.parent == DIST and path.is_file(), f"missing {path}")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {path}")
        artifacts[path.suffix] = path
    check(set(artifacts) == {".whl", ".zip"}, "missing distribution artifact")
    env = os.environ.copy()
    for name in ("PYTHONPATH", "MEMORYBATTER_LIBRARY", "MEMORYBATTER_MODEL_DIR", "MEMORYBATTER_VISION_DIR"):
        env.pop(name, None)
    env["PYTHONUTF8"] = "1"
    if semantic:
        env["MEMORYBATTER_MODEL_DIR"] = str(ROOT / ".models" / "bge-small-zh-v1.5")
    if media:
        env["MEMORYBATTER_VISION_DIR"] = str(ROOT / ".models" / "chinese-clip-vit-base-patch16")
    scratch = ROOT / ".bench"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        temp = Path(directory)
        with zipfile.ZipFile(artifacts[".zip"]) as z:
            check(z.testzip() is None, "corrupt ZIP")
            for name in z.namelist():
                path = Path(name)
                check(not path.is_absolute() and path.parts[0] == "MemoryBatter"
                      and not set(path.parts).intersection({"..", ".models", ".bench", ".git"}),
                      f"unexpected path {name}")
                check(z.read(name) == (ROOT.joinpath(*path.parts[1:])).read_bytes(), f"stale ZIP member {name}")
            z.extractall(temp)
        bundle = temp / "MemoryBatter"
        license_text = (ROOT / "LICENSE").read_bytes()
        check((bundle / "LICENSE").read_bytes() == license_text, "missing or stale ZIP license")
        dll = (bundle / "target" / "release" / "memorybatter.dll").read_bytes()
        check_build_paths(dll, "memorybatter.dll")
        check_build_paths((bundle / "target" / "release" / "mb.exe").read_bytes(), "mb.exe")
        with zipfile.ZipFile(artifacts[".whl"]) as wheel:
            check(wheel.testzip() is None, "corrupt wheel")
            metadata_path, = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
            metadata = BytesParser().parsebytes(wheel.read(metadata_path))
            check(metadata["License-Expression"] == "GPL-3.0-only", "incorrect wheel license expression")
            check("LICENSE" in metadata.get_all("License-File", []), "missing wheel license metadata")
            info = metadata_path.rsplit("/", 1)[0]
            check(wheel.read(f"{info}/licenses/LICENSE") == license_text, "stale wheel license")
            source = f"Source, https://github.com/Genhutao/AI-memorybatter/tree/v{metadata['Version']}"
            check(source in metadata.get_all("Project-URL", []), "incorrect wheel source link")
            check(wheel.read("memorybatter/memorybatter.dll") == dll, "stale DLL in wheel")
            check(wheel.read("memorybatter/THIRD_PARTY_NOTICES.txt") ==
                  (bundle / "docs" / "THIRD_PARTY_NOTICES.txt").read_bytes(), "missing native notices")
            for source in (bundle / "python" / "memorybatter").glob("*.py"):
                check(wheel.read("memorybatter/" + source.name) == source.read_bytes(),
                      f"stale Python module {source.name}")
        response = subprocess.run([bundle / "target" / "release" / "mb.exe", "--dim", "3"],
                                  input=(bundle / "examples" / "demo.jsonl").read_bytes(),
                                  check=True, stdout=subprocess.PIPE, cwd=bundle, env=env)
        lines = [json.loads(line) for line in response.stdout.splitlines()]
        check(len(lines) == 5 and all(item["ok"] for item in lines), "CLI request failed")
        check(lines[1]["result"]["hits"][0]["id"] == "m1", "mixed CLI query")
        check(lines[2]["result"]["hits"][0]["id"] == "m2", "link query")
        check(lines[3]["result"]["hits"][0]["id"] == "m2", "feedback query")
        check(lines[4]["result"]["live"] == 3, "CLI data count")
        for flags in ([[], ["--semantic"]] if semantic else [[]]):
            raw = subprocess.check_output([sys.executable, "examples/demo.py", *flags], cwd=bundle, env=env)
            result = json.loads(raw)
            check(result["hits"][0]["id"] == "m1" and result["hits"][0]["evidence"], "Python demo")
        install = temp / "wheel"
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--target", str(install), str(artifacts[".whl"])], cwd=temp, check=True, env=env)
        env["PYTHONPATH"] = str(install)
        if semantic:
            subprocess.run([sys.executable, "-m", "memorybatter.prepare_encoder", "--check"],
                           cwd=temp, check=True, env=env, stdout=subprocess.PIPE)
        test = """
from pathlib import Path
import sys
import memorybatter as mb
assert Path(mb.__file__).resolve().is_relative_to(Path("wheel").resolve())
encoder = mb.Encoder() if sys.argv[1] == "yes" else None
with mb.MemoryDB("test.mbdb", encoder=encoder) as db:
    db.upsert({"id":"x", "clues":["青鸟"], "timestamp":30, "text":"青鸟发布日期"})
    db.checkpoint()
with mb.MemoryDB("test.mbdb", encoder=encoder) as db:
    result = db.search("发布日期", filter={"all_clues":["青鸟"], "until":31})
    hit = result["hits"][0]
    assert hit["id"] == "x" and hit["evidence"]["lexical"] > 0
    if encoder:
        assert hit["evidence"]["semantic"] is not None
print(mb.__file__)
"""
        subprocess.run([sys.executable, "-c", test, "yes" if semantic else "no"],
                       cwd=temp, check=True, env=env)
        if semantic:
            # Exercise the documented import/search workflow from the installed
            # package, without the checkout on sys.path or a running service.
            command = [sys.executable, "-m", "memorybatter", "--db", "cli.mbdb", "--semantic"]
            source = bundle / "data" / "semantic_memories.jsonl"
            loaded = json.loads(subprocess.check_output(
                [*command, "ingest", source, "--checkpoint"], cwd=temp, env=env))
            check(loaded["result"]["live"] == len(source.read_bytes().splitlines()), "wheel importer")
            question = json.loads((bundle / "data" / "semantic_queries.jsonl").read_bytes().splitlines()[0])
            answer = json.loads(subprocess.check_output(
                [*command, "search", question["text"], "--limit", "3"], cwd=temp, env=env))
            check(answer["result"]["hits"][0]["id"] in question["relevant"], "wheel semantic CLI")
        if media:
            subprocess.run([sys.executable, "-m", "memorybatter.prepare_vision", "--check"],
                           cwd=temp, check=True, env=env, stdout=subprocess.PIPE)
            from PIL import Image
            album = temp / "album"
            album.mkdir()
            for index, color in enumerate(("red", "lime", "blue")):
                Image.new("RGB", (200, 110), color).save(album / f"p{index}.png")
            (album / "note.md").write_text("下周五验收项目", encoding="utf-8")
            (album / "a.txt").write_text("纯红色的背景，整幅都是红色。", encoding="utf-8")
            (album / "b.txt").write_text("纯蓝色的背景，整幅都是蓝色。", encoding="utf-8")
            media_command = [sys.executable, "-m", "memorybatter", "media", "--db", "assets.mbdb"]

            def call(*args):
                response = json.loads(subprocess.check_output([*media_command, *args], cwd=temp, env=env))
                check(response["ok"], "media CLI response")
                return response["result"]

            loaded = call("ingest", "album", "--vision", "clip", "--clue", "测试", "--checkpoint",
                          *(["--semantic"] if semantic else []))
            check(loaded["indexed"] == 6 and loaded["failed"] == 0, "wheel media import")
            answer = call("search", "蓝色", "--channel", "visual", "--require-clue", "测试",
                          "--limit", "1", "--html", "out.html")
            check(answer["hits"][0]["source"]["name"] == "p2.png", "visual query in installed wheel")
            check("data:image/jpeg;base64," in (temp / "out.html").read_text("utf-8"), "media preview")
            answer = call("search", "--image", str(album / "p0.png"), "--limit", "1")
            check(answer["hits"][0]["source"]["name"] == "p0.png", "image query in installed wheel")
            answer = call("search", "验收项目", "--limit", "1")
            check(answer["hits"][0]["source"]["name"] == "note.md", "cross-format text retrieval")
            answer = call("search", "--image", str(album / "p2.png"), "--channel", "text",
                          "--clue-group", "测试", "其他", "--html", "cross.html", "--show-reference")
            check(answer["stats"]["plan"] == "cross" and answer["hits"][0]["source"]["name"] == "b.txt"
                  and "cross" in answer["hits"][0]["evidence"], "image-to-passage in installed wheel")
            check("data:image/jpeg;base64," in (temp / "cross.html").read_text("utf-8"), "reference preview")
            note = call("note", "车票改签到明早。", "--source-id", "trip", "--title", "行程", "--clue", "测试")
            check(note["path"] is None and call("read-note", "trip") == "车票改签到明早。", "wheel notes")
            answer = call("search", "--image", str(album / "p2.png"), "--channel", "text", "--associate")
            associated = [h for h in answer["hits"] if h["source"]["id"] == "trip"]
            check(answer["stats"]["visual_seed_only"] and len(associated) == 1
                  and associated[0]["evidence"]["association"]["via_name"] == "p2.png",
                  "image to linked note in installed wheel")
            print("Verified media CLI, Chinese CLIP, image-to-text, inline notes, associations, filters and HTML.")
    print("Verified SHA-256, GPL-3.0-only, packaged sources, CLI, ZIP examples, isolated wheel and snapshot reopen.",
          "Local semantic encoder verified." if semantic else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", action="store_true", help="also use the prepared local Chinese model")
    parser.add_argument("--media", action="store_true", help="also test Chinese CLIP and local media CLI")
    options = parser.parse_args()
    verify(options.semantic, options.media)
