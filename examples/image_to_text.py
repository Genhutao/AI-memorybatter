# SPDX-License-Identifier: GPL-3.0-only
"""Build local image-to-text and association reports using a bundled scikit-image sample.

Run python examples/image_to_text.py .bench/launch after preparing Chinese CLIP.
Neither the sample image nor any user content is distributed with this example.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import MediaDB, VisionEncoder  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new local directory for files, index, JSON and HTML")
    args = parser.parse_args()
    import skimage
    model = VisionEncoder()
    data = Path(skimage.__file__).resolve().parent / "data"
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference = output / "参考图.jpg"
    shutil.copyfile(data / "rocket.jpg", reference)
    notes = output / "独立记录"
    notes.mkdir()
    # The query picture stays outside the collection. The first passage
    # establishes an event, other files carry its project and time context.
    entries = [
        ("现场日志.md", "火箭点火后离开发射塔，明亮的尾焰划过蓝天，地面腾起一团浓烟。",
         ["远航计划", "陈工"], ["观测组"], 0),
        ("解说字幕.srt", "1\n00:00:02,500 --> 00:00:05,800\n运载火箭升空，飞行姿态正常。", [], [], 6000),
        ("影像笔记", "拍摄前检查镜头、三脚架和快门线。\n倒计时结束，发射台旁白烟翻滚，火箭升空。", [], [], 8100),
        ("交通安排.csv", "陈工,文昌站,返程车票已改签到次日早班车。", ["远航计划", "陈工"], ["观测组"], 360),
        ("设备交接.txt", "返程前将两块备用电池、存储卡和对讲机交回库房。", ["远航计划"], [], 7200),
        ("值班记录.html", "<main><p>打开东侧通道，第二批工作人员已经抵达集合点。</p></main>", [], ["观测组"], -180),
        ("早餐清单.md", "咖啡杯和小碟子摆在靠窗的木桌上。", ["咖啡店"], [], -86400),
        ("领养日记.txt", "小猫靠在沙发上，盯着窗外的小鸟。", ["家里"], [], -36000),
        ("物流单.csv", "南仓,另一批零件下周送达。", ["仓储"], [], -36010),
    ]
    with MediaDB(output / "launch.mbdb", vision=model) as db:
        for i, (name, body, clues, tags, offset) in enumerate(entries):
            options = dict(source_id=f"entry-{i}", clues=clues, tags=tags, timestamp=1700000000 + offset)
            if Path(name).suffix:
                path = notes / name
                path.write_text(body, encoding="utf8")
                db.index_file(path, **options)
            else:
                db.index_note(body, title=name, **options)
        db.checkpoint()
        # Keep the same image embedding across the two searches.
        vector = db.image_vector(reference)
        direct = db.search(visual_vector=vector, channel="text", limit=3)
        related = db.search(visual_vector=vector, channel="text", associate=True, association_window=600, limit=6)
        db.write_html(direct, output / "index.html", title="从画面找到文字记录", reference=reference)
        db.write_html(related, output / "related.html", title="发射现场与相关行程", reference=reference)
        result = {"direct": direct, "related": related}
        (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                              encoding="utf8")
        print(json.dumps({"files": db.stats()["files"], "notes": db.stats()["notes"],
                          "indexed_images": db.stats()["images"],
                          "direct": [h["source"]["name"] for h in direct["hits"]],
                          "linked": [h["source"]["name"] for h in related["hits"]
                                     if "association" in h["evidence"]],
                          "reports": [str(output / name) for name in ("index.html", "related.html")]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
