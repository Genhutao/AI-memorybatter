"""Measure offline visual retrieval using only sample images bundled with scikit-image.

The data package supplies the files on the test machine. Images, vectors, names of
directories and constructed search indexes are not exported in the measurements.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import MediaDB, VisionEncoder  # noqa: E402

# Two fixed descriptions per image. The second often leaves out the object name.
# This is a small development set, not an independent evaluation of generalization.
PROMPTS = {
    "astronaut.png": ("一位宇航员", "身穿航天服的女士"),
    "chelsea.png": ("一只猫", "小猫的眼睛和胡须"),
    "coffee.png": ("一杯咖啡", "杯子放在碟子上"),
    "rocket.jpg": ("火箭发射", "发射台上空的飞行器"),
    "horse.png": ("马的剪影", "奔跑的马匹"),
    "coins.png": ("许多硬币", "一排排圆形的金属钱币"),
    "camera.png": ("摄影师和照相机", "有人在操作三脚架上的设备"),
    "clock_motion.png": ("模糊的时钟", "钟表上的指针"),
    "hubble_deep_field.jpg": ("深空中的星系", "密密麻麻的星空"),
    "moon.png": ("月球表面", "月亮上大大小小的环形山"),
    "motorcycle_left.png": ("一辆摩托车", "停放的两轮机车"),
    "brick.png": ("砖墙", "层层堆叠的长方形砖块"),
    "grass.png": ("地上的草", "草坪的纹理"),
    "gravel.png": ("碎石子", "地面上很多小石头"),
    "chessboard_RGB.png": ("棋盘", "黑白相间的正方形格子"),
    "page.png": ("一页英文文字", "纸张上的印刷体"),
}


def _percentiles(values):
    values = sorted(values)
    return {"samples": len(values), **{f"p{p}_us": round(values[(len(values)*p+99)//100 - 1], 1)
                                      for p in (50, 95, 99)}}


def _summary(rows):
    n = len(rows)
    return {"count": n, "top1": sum(r == 1 for r in rows), "top3": sum(r <= 3 for r in rows),
            "top5": sum(r <= 5 for r in rows), "mrr": round(sum(1/r for r in rows)/n, 5)}


def _rank(result, expected):
    return next(i for i, hit in enumerate(result["hits"], 1) if hit["source"]["id"] == expected)


def _video_evaluation(directory, vision, descriptions, precomputed):
    """Rank a source file and exact sampled timestamp, including codec loss."""
    import av
    from PIL import Image

    def rank(result, image):
        source, scene = divmod(int(image), 4)
        return next(i for i, hit in enumerate(result["hits"], 1)
                    if (hit["source"]["id"], hit["location"]["start_ms"]) == (str(source), scene * 1000))

    with MediaDB(directory / "videos", vision=vision) as db:
        for index in range(4):
            movie = directory / f"clip-{index}.mp4"
            with av.open(str(movie), mode="w") as out:
                stream = out.add_stream("mpeg4", rate=4)
                stream.width = stream.height = 320
                stream.pix_fmt = "yuv420p"
                for i in range(index * 4, index * 4 + 4):
                    with Image.open(directory / f"{i}.png") as source:
                        frame = source.convert("RGB").resize((320, 320), Image.Resampling.BICUBIC)
                    for _ in range(4):
                        for packet in stream.encode(av.VideoFrame.from_image(frame)):
                            out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
            info = db.index_file(movie, source_id=str(index), timestamp=1000 + index,
                                 every_ms=1000, scene_threshold=None)
            assert info["images"] == 4
        text_ranks = [rank(db.search(q, channel="visual", kind="video", limit=16), expected)
                      for q, expected in descriptions]
        image_ranks = [rank(db.search(visual_vector=v, kind="video", limit=16), i)
                       for i, v in enumerate(precomputed)]
        return {"pyav": av.__version__, "codec": "mpeg4", "files": 4, "scenes_per_file": 4,
                "sample_interval_ms": 1000, "sampled_frames": db.stats()["images"],
                "description": _summary(text_ranks), "image_query": _summary(image_ranks),
                "description_ranks": text_ranks, "image_ranks": image_ranks}


def evaluate(directory, rounds, *, video=False):
    import skimage
    import psutil
    from PIL import Image

    data = Path(skimage.__file__).resolve().parent / "data"
    vision = VisionEncoder()
    profile = {"model": vision.model_id, "split": vision.split, "sample_package": skimage.__version__,
               "images": len(PROMPTS), "rounds": rounds, "graph": "hnsw", "query_limit": 5}
    labeled = [(question, str(i)) for i, prompts in enumerate(PROMPTS.values()) for question in prompts]
    images = []
    startup = perf_counter_ns()
    with MediaDB(directory / "index", vision=vision) as db:
        for i, filename in enumerate(PROMPTS):
            source = data / filename
            if not source.is_file():
                raise FileNotFoundError(f"Required local sample is missing: {filename}")
            # Neutral filenames prevent the lexical route leaking a ground-truth label.
            sanitized = directory / (str(i) + ".png")
            with Image.open(source) as raw:
                image = raw.convert("RGB")
                image.save(sanitized)
                # Independent query pixels: central 90% crop, downsampled and recompressed.
                x, y = image.size
                crop = image.crop((x // 20, y // 20, x - x // 20, y - y // 20))
                crop.thumbnail((176, 176))
                encoded = BytesIO()
                crop.save(encoded, format="JPEG", quality=65)
                encoded.seek(0)
                with Image.open(encoded) as query:
                    images.append(query.convert("RGB"))
            db.index_file(sanitized, source_id=str(i), timestamp=1000 + i)
        profile["ingest_seconds"] = round((perf_counter_ns() - startup)/1e9, 3)
        profile["visual_dimension"] = db.stats()["visual"]["dimension"]
        text_ranks, image_ranks, details, precomputed = [], [], [], []
        for q, expected in labeled:
            response = db.search(q, channel="visual", limit=len(images))
            rank = _rank(response, expected)
            text_ranks.append(rank)
            details.append({"query": q, "target": list(PROMPTS)[int(expected)], "rank": rank,
                            "first": list(PROMPTS)[int(response["hits"][0]["source"]["id"])]})
        for i, image in enumerate(images):
            vector = db.image_vector(image)
            precomputed.append(vector)
            response = db.search(visual_vector=vector, limit=len(images))
            image_ranks.append(_rank(response, str(i)))
        profile["description"] = _summary(text_ranks)
        profile["image_query"] = _summary(image_ranks)
        profile["per_query"] = details
        profile["image_ranks"] = dict(zip(PROMPTS, image_ranks, strict=True))
        timings = {}
        vision.clear_cache()
        for label, samples, iterations in (
                ("uncached_text", [{"text": q, "channel": "visual"} for q, _ in labeled], 1),
                ("cached_text", [{"text": q, "channel": "visual"} for q, _ in labeled], rounds),
                ("precomputed_image", [{"visual_vector": v} for v in precomputed], rounds)):
            wall, core = [], []
            psutil.cpu_percent()
            for _ in range(iterations):
                for args in samples:
                    start = perf_counter_ns()
                    result = db.search(limit=5, **args)
                    wall.append((perf_counter_ns()-start)/1000)
                    core.append(result["stats"]["engine_us"])
            timings[label] = {"system_cpu_percent": psutil.cpu_percent(),
                              "end_to_end": _percentiles(wall), "native": _percentiles(core)}
        profile["timings"] = timings
    if video:
        profile["video"] = _video_evaluation(directory, vision, labeled, precomputed)
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--video", action="store_true",
                        help="also measure file and time localization in four generated MP4s")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    tmp = ROOT / ".bench"
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        report = evaluate(Path(directory), args.rounds, video=args.video)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_query", "image_ranks")}, indent=2))
