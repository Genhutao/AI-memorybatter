"""中文检索示例。默认在内存中演示，加 --db 可保存，加 --semantic 启用本地 BGE。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import Encoder, MemoryDB  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--db", type=Path)
    args = parser.parse_args()
    notes = [
        {"id": "m1", "text": "周三小林把青鸟项目的上线日期改到了下周一。", "timestamp": 1735700400,
         "clues": ["小林", "青鸟"], "tags": ["会议"], "attrs": {"组": "产品"}, "links": ["m2"]},
        {"id": "m2", "text": "青鸟项目仍需在发布前完成登录页的验收。", "timestamp": 1735704000,
         "clues": ["青鸟", "登录页"], "tags": ["任务"], "attrs": {"组": "产品"}},
        {"id": "m3", "text": "小林把白鹭的上线时间推迟到三月。", "timestamp": 1735705800,
         "clues": ["小林", "白鹭"], "tags": ["会议"], "attrs": {"组": "产品"}},
        {"id": "m4", "text": "青鸟上个月的版本已对外发布。", "timestamp": 1733025600,
         "clues": ["青鸟"], "tags": ["公告"], "attrs": {"组": "产品"}},
    ]
    encoder = Encoder() if args.semantic else None
    with MemoryDB(args.db, encoder=encoder) as db:
        # A dedicated example directory can be reused without creating new tombstones.
        if db.stats()["live"] == 0:
            db.apply(upsert=notes)
            db.checkpoint()
        result = db.search(
            "谁修改了上线时间？", clues=["小林"],
            filter={"all_clues": ["青鸟"], "from": 1735689600, "until": 1735776000,
                    "attrs": {"组": "产品"}},
            near={"at": 1735700300, "half_life": 3600},
            limit=2,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
