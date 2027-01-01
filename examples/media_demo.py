"""Build a local cross-format demonstration from bundled scikit-image samples.

Run inside a source checkout after preparing Chinese CLIP and BGE. All output is
written under a new directory. No images or generated databases are committed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import Encoder, MediaDB, VisionEncoder  # noqa: E402


def sample_video(data, sources):
    """Prepare a short silent, time-coded fixture from local sample images."""
    import av
    from PIL import Image, ImageOps
    destination = sources / "观测片段.mp4"
    with av.open(str(destination), mode="w") as output:
        stream = output.add_stream("libx264" if "libx264" in av.codecs_available else "mpeg4", rate=8)
        stream.width, stream.height = 640, 400
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 2
        stream.codec_context.gop_size = 16
        for name in ("moon.png", "rocket.jpg", "hubble_deep_field.jpg"):
            with Image.open(data / name) as image:
                scene = ImageOps.fit(image.convert("RGB"), (640, 400), Image.Resampling.LANCZOS)
            for _ in range(16):
                for packet in stream.encode(av.VideoFrame.from_image(scene)):
                    output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    destination.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n月面观测与环形山\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\n探索太空的航天任务，火箭发射\n\n"
        "3\n00:00:04,000 --> 00:00:06,000\n星系深空观测\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="create this new directory")
    parser.add_argument("--query", default="探索太空的航天任务")
    args = parser.parse_args()
    import skimage
    data = Path(skimage.__file__).resolve().parent / "data"
    demos = [("astronaut.png", "出发前的肖像.png"), ("rocket.jpg", "观测记录 01.jpg"),
             ("hubble_deep_field.jpg", "观测记录 02.jpg"), ("moon.png", "月面特写.png"),
             ("chelsea.png", "午后的窗台.png"), ("coffee.png", "桌边的杯子.png"),
             ("camera.png", "拍摄现场.png"), ("coins.png", "收藏品.png")]
    encoder, vision = Encoder(), VisionEncoder()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "samples"
    sources.mkdir()
    for original, name in demos:
        shutil.copyfile(data / original, sources / name)
    sample_video(data, sources)
    (sources / "任务手记.md").write_text(
        "太空探索计划\n出发前，请核对航天服的清单。抵达月球附近后，按预定轨道拍摄月面和远处的星系。",
        encoding="utf-8")
    (sources / "观测安排.csv").write_text(
        "08:30,航天任务小组讨论火箭发射窗口\n19:00,观测站试拍深空星系\n21:30,整理观测日志",
        encoding="utf-8")
    with MediaDB(output / "library.mbdb", vision=vision, encoder=encoder) as db:
        info = db.index_directory(sources, clues=["演示"], align_captions=True, fail_fast=True)
        db.checkpoint()
        result = db.search(args.query, limit=6, group_by_source=True, filter={"all_clues": ["演示"]})
        report = db.write_html(result, output / "index.html", title=args.query)
        frames = db.search(image=sources / "观测记录 01.jpg", channel="visual", kind="video", limit=3)
        db.write_html(frames, output / "frames.html", title="用参考图定位火箭发射画面")
        (output / "results.json").write_text(json.dumps({"mixed": result, "video": frames},
                                                       ensure_ascii=False, indent=2), encoding="utf8")
        print(json.dumps({"ingestion": info, "page": str(report),
                          "matches": [hit["source"]["name"] for hit in result["hits"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
