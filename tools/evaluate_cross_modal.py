# SPDX-License-Identifier: GPL-3.0-only
"""Image -> independent Chinese passages. No image enters the corpus or the output."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import distribution
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from memorybatter import MediaDB, VisionEncoder  # noqa: E402


# Fixed before measurement. One labelled target and two unrelated/nearby topics
# per image. Different topics can plausibly match more than one sample.
CASES = (
    ("astronaut.png", "女宇航员穿着航天服拍了纪念照，身旁是头盔。", "潜水员调整好面罩跳进水中。", "工程师戴上安全帽去检查设备。"),
    ("chelsea.png", "猫咪把脸凑到镜头前，眼睛和长长的胡须都看得很清楚。", "小狗追着皮球跑过院子。", "孩子给兔子喂了一片菜叶。"),
    ("coffee.png", "早餐点了一杯咖啡，店员把杯子放在小碟子上递给我。", "刚买的保温瓶漏水了。", "晚餐的汤碗已经收进柜子里。"),
    ("rocket.jpg", "火箭飞离发射塔，尾焰在空中划过，地面腾起大片烟雾。", "客机起飞后开始供应早餐。", "海边的灯塔要重新粉刷了。"),
    ("horse.png", "马儿一路小跑，我只来得及画下它的剪影。", "农场的奶牛正在吃草。", "树下有一群黑色的山羊。"),
    ("coins.png", "爷爷把收藏的硬币拿出来，一枚一枚排成好几行。", "储蓄罐里还有几张纸币。", "在缝纫盒里找到了几颗纽扣。"),
    ("camera.png", "摄影师弯着腰，在三脚架旁操作照相机。", "登山前要检查背包和手杖。", "电工在梯子上安装新的照明灯。"),
    ("clock_motion.png", "墙上的时钟拍糊了，依稀还能看到表盘和指针。", "手机闹铃定在明早七点。", "汽车的仪表盘显示油量不足。"),
    ("hubble_deep_field.jpg", "深空观测记录了密密麻麻的遥远星系，形态各异。", "山下的小镇亮起万家灯火。", "雨滴在漆黑的玻璃窗上闪光。"),
    ("moon.png", "透过望远镜，月球表面大大小小的环形山清晰可见。", "火山喷发后岛屿面积变大。", "云层遮住了傍晚的太阳。"),
    ("motorcycle_left.png", "那辆摩托车停在原地，车轮和发动机都看得很清楚。", "车棚里停了一排共享单车。", "公交车刚开出车站。"),
    ("brick.png", "旧砖墙上，一层层砖块之间留着细细的灰缝。", "浴室要重新铺白色瓷砖。", "木屋外面的栅栏刷成了红色。"),
    ("grass.png", "我俯身近看草坪，画面里全是细密的草叶。", "一排杉树挡住了风。", "菜地里结满了小番茄。"),
    ("gravel.png", "路面铺满了碎石子，石块大小不一，挨得很密。", "沙滩上有很多贝壳。", "每颗葡萄都洗净后再装盘。"),
    ("chessboard_RGB.png", "棋盘上是整齐排列的黑白相间的正方形格子。", "钢琴的黑键掉了一块。", "斑马身上的条纹非常醒目。"),
    ("page.png", "这页印刷品上有好几行英文，像是从一本书里拍下来的。", "老师把作业手写在黑板上。", "这张地图标出了三条路线。"),
)


# A second set of images and independent labels, kept out of calibration.
HOLDOUT = (
    ("scikit-learn:sklearn/datasets/images/china.jpg", "古建筑的屋檐翘起，红墙和精美的中式装饰在阳光下格外醒目。", "推开教堂的彩色玻璃门。", "施工队正在搭建红色帐篷。"),
    ("scikit-learn:sklearn/datasets/images/flower.jpg", "近距离看这朵粉红色的花，背景是虚化的绿叶。", "秋天的枫叶掉了一地。", "公园里有一排新种的小树。"),
    ("ultralytics:ultralytics/assets/bus.jpg", "街上的行人从一辆停着的公共汽车旁走过。", "乡间公路上有一辆小轿车抛锚了。", "窗外的火车正缓缓驶离站台。"),
    ("ultralytics:ultralytics/assets/zidane.jpg", "两名穿着白衬衣打着领带的男子并肩站在一起。", "一件白色的外套挂在门后。", "小朋友在草坪上踢足球。"),
    ("matplotlib:matplotlib/mpl-data/sample_data/grace_hopper.jpg", "穿军装的女士在旗帜前拍了一张正式的个人肖像。", "毕业典礼上大家穿上了学士服。", "早晨学生们在操场上升旗。"),
    ("matplotlib:matplotlib/mpl-data/sample_data/Minduka_Present_Blue_Pack.png", "包装好的蓝色礼物盒上系着漂亮的丝带。", "书桌上放着一个笔筒。", "打包好的纸箱准备寄往外地。"),
    ("scikit-image:skimage/data/retina.jpg", "眼底照片里红色的视网膜上分布着细细的血管。", "黄昏的天空被染成了红色。", "眼镜盒放在药柜的抽屉里。"),
    ("scikit-image:skimage/data/text.png", "灰色纸上用笔写了好几行数学公式和符号。", "键盘上的字母已经磨掉了。", "复印机把英文杂志卡住了。"),
    ("scikit-image:skimage/data/ihc.png", "显微镜下的组织切片里有很多染色的细胞核。", "石榴剥开后有许多红籽。", "调色盘上还留有颜料。"),
    ("scikit-image:skimage/data/cell.png", "暗灰背景上有一个发白的圆形亮点，像单个悬浮细胞。", "投影仪在墙上投出亮矩形。", "水中的气泡聚成一团。"),
    ("scikit-image:skimage/data/logo.png", "圆形标志分成橙色和绿色两块，中间是弯曲的白线。", "在果盘中摆放橙子和青苹果。", "白色圆盘上画着一架飞机。"),
    ("scikit-image:skimage/data/color.png", "黑色背景上的彩色色轮从白色中心向四周渐变。", "雨后天边挂着一道彩虹。", "黑色的唱片放在架子上。"),
)


def _pct(values):
    values = sorted(values)
    return {"samples": len(values), **{f"p{p}_us": round(values[(len(values)*p+99)//100 - 1], 1)
                                      for p in (50, 95, 99)}}


def _fillers(count, holdout):
    # Fixed templates for a load test, not more manually judged examples.
    randomizer = random.Random(9941 if holdout else 74)
    places = "会议室 客厅 前台 办公楼 广场 操场 码头 饭店 花园 停车场 展厅 实验室 银行 医院 地铁站 候车室".split()
    things = "皮包 餐具 海报 日历 轮胎 石材 传真机 豆子 电视机 工具箱 蓝牙音箱 桌子 摄像头 望远镜 凭证 照片".split()
    verbs = "打包 搬运 送来 回收 整理 检查 登记 清点".split()
    pick = randomizer.choice
    for n in range(count):
        if holdout:
            yield f"{n+1}，从{pick(places)}到{pick(places)}，{pick(things)}和{pick(things)}都已经{pick(verbs)}完毕。"
        else:
            yield f"第{n+1}号任务，周{pick('一二三四五六日')}在{pick(places)}{pick(verbs)}{pick(things)}。"


def _corpus(work, db, count, cases, inline):
    rows = [(idx, text) for i, (_, target, *others) in enumerate(cases)
            for idx, text in [(i, target), (None, others[0]), (None, others[1])]]
    random.Random(4167).shuffle(rows)
    expected = {}
    for i, (idx, text) in enumerate(rows):
        ext = ("txt", "md", "html", "csv", "srt")[i % 5]
        path = work / f"{i:04d}.{ext}"
        if ext == "html":
            text = f"<article><p>{text}</p></article>"
        if ext == "srt":
            text = "1\n00:00:00,200 --> 00:00:02,000\n" + text
        path.write_text(text, encoding="utf8")
        db.index_file(path, source_id=str(i), timestamp=1)
        if idx is not None:
            expected[idx] = str(i)
    if count and inline:
        fillers = enumerate(_fillers(count, cases is HOLDOUT))
        for first in range(0, count, 1024):
            rows = [next(fillers) for _ in range(min(1024, count - first))]
            db.index_notes(dict(text=body, source_id=f"n{i}", title=f"记录 {i}", timestamp=1,
                                clues=[f"活动{i % 317}"], tags=[f"分类{i % 19}"]) for i, body in rows)
    elif count:
        path = work / "extra.csv"
        path.write_text("\n".join(_fillers(count, cases is HOLDOUT)), encoding="utf8")
        db.index_file(path, source_id="extra", timestamp=1, batch_size=128)
    db.checkpoint()
    return expected


def _probe(path):
    from PIL import Image
    with Image.open(path) as frame:
        frame = frame.convert("RGB")
    w, h = frame.size
    small = frame.crop((w // 16, h // 16, w - w // 16, h - h // 16))
    small.thumbnail((192, 192), Image.Resampling.LANCZOS)
    buf = BytesIO()
    small.save(buf, format="JPEG", quality=70)
    buf.seek(0)
    with Image.open(buf) as img:
        return frame, img.convert("RGB")


def _table(ranks):
    return {"queries": len(ranks),
            **{f"top{k}": sum(1 for r in ranks if r and r <= k) for k in (1, 3, 5)}}


def _verify_notes(db, extra, holdout):
    """Verify original bytes after reopening. Keep this outside all timed query loops."""
    for i, expected in enumerate(_fillers(extra, holdout)):
        if db.read_note(f"n{i}") != expected:
            raise ValueError(f"Corrupt or missing note n{i}")
    return extra


def _filtered_notes(db, probes, count, rounds):
    """Independently derive all matching note IDs and compare the full filtered sets."""
    if count < 32768:
        return None
    checked = []
    sizes = []
    for i, vector in enumerate(probes):
        clues = (i, i + 1)
        tags = (i % 19, (i + 1) % 19)
        eligible = {f"n{j}" for clue in clues for j in range(clue, count, 317) if j % 19 in tags}
        filters = {"clue_groups": [[f"活动{k}" for k in clues]], "tag_groups": [[f"分类{k}" for k in tags]],
                   "from": 1, "until": 2}
        query = dict(visual_vector=vector, kind="note", channel="text", filter=filters)
        full = db.search(**query, limit=10000, mode="exact")["hits"]
        if len(full) != len(eligible) or {h["source"]["id"] for h in full} != eligible:
            raise ValueError("Group and time filters do not match the source records")
        checked.append((query, [h["id"] for h in full[:5]]))
        sizes.append(len(full))
    times = []
    for _ in range(rounds):
        for query, expected in checked:
            start = perf_counter_ns()
            actual = db.search(**query, limit=5)
            times.append((perf_counter_ns() - start) / 1000)
            if [h["id"] for h in actual["hits"]] != expected:
                raise ValueError("Filtered rank order differs from exact search")
    return {"queries": len(checked), "eligible_min": min(sizes), "eligible_max": max(sizes),
            "all_eligible_ids_verified": True, "precomputed": _pct(times)}


def _grouped_files(db, probes, labels, rounds):
    """Compare grouped Top-5 with each file's best full-precision hit, independently."""
    # All handwritten files were inserted in numeric order with the same
    # timestamp. The CSV was inserted last. Newer rows win exact score ties.
    sources = [str(i) for i in range(3 * len(labels))] + ["extra"]
    options = dict(channel="text", limit=5, group_by_source=True)
    expected = []
    for vector in probes:
        best = []
        for i, source in enumerate(sources):
            hit = db.search(visual_vector=vector, source_id=source, channel="text", mode="exact", limit=1)["hits"][0]
            best.append((hit["score"], i, hit["source"]["id"], hit["id"]))
        expected.append([row[2:] for row in sorted(best, reverse=True)[:5]])
    times, answers = [], []
    supplements = 0
    for iteration in range(rounds):
        for i, vector in enumerate(probes):
            start = perf_counter_ns()
            result = db.search(visual_vector=vector, **options)
            times.append((perf_counter_ns() - start) / 1000)
            ids = [(h["source"]["id"], h["id"]) for h in result["hits"]]
            if not iteration:
                answers.append(ids)
                supplements += "other_sources" in result["stats"]["channels"]
            elif ids != answers[i]:
                raise ValueError("Unstable grouping across repeated queries")
    def source_ids(row):
        return [source for source, _ in row]
    matches = sum(source_ids(a) == source_ids(b) for a, b in zip(answers, expected, strict=True))
    return {"queries": len(probes), "sources": len(sources), "supplemented": supplements,
            "minimum_distinct": min(len(set(source_ids(row))) for row in answers),
            "exact_ordered_top5_sources": matches,
            "exact_ordered_top5_fragments": sum(a == b for a, b in zip(answers, expected, strict=True)),
            "target_in_top5": sum(labels[i // 2] in source_ids(row) for i, row in enumerate(answers)),
            "precomputed": _pct(times)}


def evaluate(work, extra, graph, rounds, batch_size, holdout=False, inline=False, replay=False):
    import onnxruntime
    import skimage
    from PIL import __version__ as pillow

    data = Path(skimage.__file__).resolve().parent / "data"
    cases = HOLDOUT if holdout else CASES
    libraries = {}
    if holdout:
        paths = []
        for key, *_ in cases:
            name, path = key.split(":", 1)
            package = distribution(name)
            libraries[name] = package.version
            paths.append(package.locate_file(path))
        samples = [_probe(path) for path in paths]
    else:
        samples = [_probe(data / row[0]) for row in cases]
    db_path = work / "docs.mbdb"
    if graph == "auto":
        graph = None
    vision = VisionEncoder(passage_batch_size=batch_size)
    marker = work / "synthetic-cross.json"
    config = {"extra": extra, "graph": graph or "auto", "batch_size": batch_size,
              "holdout": holdout, "inline": inline, "model": vision.model_id,
              "cases": sha256(json.dumps(cases).encode()).hexdigest()}
    if replay:
        saved = json.loads(marker.read_bytes())
        if saved["config"] != config or not (db_path / "media.sqlite3").is_file():
            raise ValueError("Use an intact synthetic corpus with its original indexing options")
        labels = {int(k): v for k, v in saved["labels"].items()}
    else:
        if db_path.exists() or marker.exists():
            raise FileExistsError("Use an empty benchmark directory")
        begin = perf_counter_ns()
        with MediaDB(db_path, vision=vision, graph=graph) as db:
            labels = _corpus(work, db, extra, cases, inline)
        build_s = round((perf_counter_ns() - begin) / 1e9, 3)
        marker.write_text(json.dumps(dict(config=config, labels=labels)), encoding="utf8")
    built = perf_counter_ns()
    with MediaDB(db_path, vision=vision, graph=graph) as db:
        opened = perf_counter_ns()
        report = db.stats()
        if report["images"] or not report["cross"]["snapshot_loaded"]:
            raise ValueError("Require a reopened text-only corpus")
        if report["cross"]["live"] != len(cases) * 3 + extra:
            raise ValueError("Unexpected number of passages")
        if report["notes"] != (extra if inline else 0):
            raise ValueError("Unexpected number of independent notes")
        # Warm the model, then query images never added to the library.
        db.image_vector(samples[0][0])
        vision.clear_cache()
        probes, details, wall, plans, answers = [], [], [], set(), []
        exact_order = 0
        for i, (original, crop) in enumerate(samples):
            item = {"sample": cases[i][0], "expected": cases[i][1]}
            for label, photo in (("original", original), ("crop", crop)):
                start = perf_counter_ns()
                response = db.search(image=photo, limit=5)
                wall.append((perf_counter_ns() - start) / 1000)
                plans.add(response["stats"]["channels"]["cross"]["plan"])
                vector = db.image_vector(photo)
                hits = response["hits"]
                rank = next((j for j, row in enumerate(hits, 1) if row["source"]["id"] == labels[i]), None)
                exact = db.search(visual_vector=vector, mode="exact", limit=5)["hits"]
                raw = db.search(visual_vector=vector, calibrate_cross=False, mode="exact", limit=5)["hits"]
                raw_rank = next((j for j, row in enumerate(raw, 1) if row["source"]["id"] == labels[i]), None)
                truth = {h["id"] for h in exact}
                exact_order += [h["id"] for h in hits] == [h["id"] for h in exact]
                answers.append([(h["id"], h["score"]) for h in hits])
                recall = len(truth.intersection(h["id"] for h in hits)) / 5
                item[label] = {"rank_at_5": rank, "raw_rank_at_5": raw_rank, "raw_first": raw[0]["text"],
                               "first": hits[0]["text"], "recall_at_5": recall,
                               "cross_shift": round(response["stats"]["cross_shift"], 5),
                               "cosine": round(hits[0]["evidence"]["cross"]["features"]["semantic"], 5)}
                probes.append(vector)
            details.append(item)
        times, engine, amortized = [], [], []
        for _ in range(rounds):
            for i, vector in enumerate(probes):
                start = perf_counter_ns()
                result = db.search(visual_vector=vector, limit=5)
                times.append((perf_counter_ns() - start) / 1000)
                engine.append(result["stats"]["engine_us"])
                if [(h["id"], h["score"]) for h in result["hits"]] != answers[i]:
                    raise ValueError("Image and precomputed vector results differ")
            for i in range(0, len(probes) - 15, 16):
                start = perf_counter_ns()
                batch = db.search_vectors(probes[i:i+16], limit=5, channel="text")
                amortized.append((perf_counter_ns() - start) / 16000)
                if [[(h["id"], h["score"]) for h in r["hits"]] for r in batch] != answers[i:i+16]:
                    raise ValueError("Single and batch results differ")
        return {"model": vision.model_id, "batch_size": batch_size, "graph": graph or "auto", "rounds": rounds,
                "cross_graph": report["cross"]["graph"], "plans": sorted(plans),
                "scikit_image": skimage.__version__, "onnxruntime": onnxruntime.__version__, "pillow": pillow,
                "holdout": holdout, "sample_libraries": libraries,
                "handwritten": 3 * len(cases), "generated": extra, "windows": report["cross"]["live"],
                "grouped_files": _grouped_files(db, probes, labels, rounds) if not inline and extra >= 8192 else None,
                "filtered_notes": _filtered_notes(db, probes, extra, rounds) if inline else None,
                "verified_notes": _verify_notes(db, extra, holdout) if inline else 0,
                "sq4_threads": os.getenv("MEMORYBATTER_SQ4_THREADS", "auto"),
                "files": report["files"], "notes": report["notes"],
                "disk_bytes": sum(p.stat().st_size for p in db_path.rglob("*") if p.is_file()),
                "build_s": None if replay else build_s, "reopen_s": round((opened - built) / 1e9, 3),
                "ordered_top5_matches_exact": exact_order,
                "rank_and_score_digest": sha256(json.dumps(answers).encode()).hexdigest(),
                "original": _table([r["original"]["rank_at_5"] for r in details]),
                "crop": _table([r["crop"]["rank_at_5"] for r in details]),
                "raw_original": _table([r["original"]["raw_rank_at_5"] for r in details]),
                "raw_crop": _table([r["crop"]["raw_rank_at_5"] for r in details]),
                "recall_at_5": round(sum(row[k]["recall_at_5"] for row in details
                                          for k in ("original", "crop")) / len(probes), 5),
                "including_image_encoding": _pct(wall), "precomputed": _pct(times), "native": _pct(engine),
                "batch16_per_image": _pct(amortized), "cases": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=int, default=0, help="additional templated records, at most 100000")
    parser.add_argument("--inline", action="store_true", help="store extra rows as independent notes with labels")
    parser.add_argument("--graph", choices=["auto", "hnsw", "sq4", "flat"], default="auto")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1, help="passage inference group size (1..64)")
    parser.add_argument("--holdout", action="store_true", help="use a second local set of 12 images")
    parser.add_argument("--output", type=Path)
    work = parser.add_mutually_exclusive_group()
    work.add_argument("--keep", type=Path, help="create and keep a new synthetic benchmark directory")
    work.add_argument("--replay", type=Path, help="reuse a --keep corpus with identical indexing options")
    args = parser.parse_args()
    if not 0 <= args.extra <= 100000 or args.rounds < 1 or not 1 <= args.batch_size <= 64:
        parser.error("Invalid number of rows, measurement rounds or passage batch size")
    scratch = ROOT / ".bench"
    scratch.mkdir(exist_ok=True)
    options = (args.extra, args.graph, args.rounds, args.batch_size, args.holdout, args.inline)
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        report = evaluate(args.keep, *options)
    elif args.replay:
        report = evaluate(args.replay, *options, replay=True)
    else:
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            report = evaluate(Path(tmp), *options)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
