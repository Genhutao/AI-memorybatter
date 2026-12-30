"""Render the local, measured experiment report from the accompanying JSON files."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MEASUREMENTS = DOCS / "measurements"


def load(name):
    return json.loads((MEASUREMENTS / f"{name}.json").read_bytes())


def experiment(name):
    data = [json.loads(line) for line in (MEASUREMENTS / f"{name}.jsonl").read_bytes().splitlines()]
    build = data[0]
    assert build["stage"] == "build"
    resources = next((row for row in data if row["stage"] == "resources"), {})
    results = [r for r in data if r["stage"] == "result"]
    assert all(0 <= r["recall_at_10"] <= 1 and 0 <= r["top1_match"] <= 1 for r in results)
    return build, resources, results


def pct(x):
    return f"{x * 100:.2f}%"


def latency(t):
    return " | ".join(f"{t[key]:,.1f}" for key in ("p50_us", "p95_us", "p99_us"))


def mib(n):
    return f"{n/1048576:,.1f}"


NAMES = {
    "timeline": "时间窗口，取最新记录", "clues": "两条软线索", "lexical": "词法",
    "semantic": "纯向量", "semantic_tag": "向量与标签硬过滤", "hybrid": "向量、文本、线索",
    "near": "混合检索加时间偏好", "slice": "混合检索加线索和时间硬过滤",
}


def search_table(results, ef):
    lines = [
        "| 查询 | 图宽度上限 | P50 µs | P95 µs | P99 µs | Recall@10 | 首位一致率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in NAMES.items():
        row = next(r for r in results if r["kind"] == key and
                   (r["ef"] == ef or key in ("timeline", "slice")))
        width = row.get("max_ef_used", row["ef"] if key not in ("timeline", "slice", "lexical", "clues") else 0)
        lines.append(f"| {name} | {width or '—'} | {latency(row['latency'])} | "
                     f"{pct(row['recall_at_10'])} | {pct(row['top1_match'])} |")
    return "\n".join(lines)


def depth_table(results):
    lines = [
        "\n### 如何选择检索深度",
        "\n下表在同一个常驻索引上重复相同的预编码查询，保持前十条输出。"
        "默认设置对应 ef=0。其余行给出可传入 search 的 ef 和 candidates 值。"
        "若需对延迟设定预算，建议用自己的查询调用 calibrate，并同时检查召回率和 P95。",
        "\n| ef / candidates | 纯向量 P50 µs | P95 µs | Recall@10 | 加标签 P50 µs | P95 µs | Recall@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        if row["kind"] != "semantic":
            continue
        ef, candidates = row["ef"], row["candidates"]
        tag = next(r for r in results if r["kind"] == "semantic_tag" and r["ef"] == ef
                   and r["candidates"] == candidates)
        cells = [f"{ef} / {candidates}"]
        for r in (row, tag):
            cells.extend([f"{r['latency']['p50_us']:,.1f}", f"{r['latency']['p95_us']:,.1f}",
                          pct(r["recall_at_10"])])
        lines.append("| " + " | ".join(cells) + " |")
    hybrid = next(r for r in results if r["ef"] == 0 and r["kind"] == "hybrid")
    proven = hybrid["plans"].get("clue_bound", 0)
    total = sum(hybrid["plans"].values())
    lines.append(f"\n本轮默认混合检索中，{proven}/{total} 次利用线索与词项的得分上界提前结束，"
                 f"平均对 {hybrid['mean_scored']:,.1f} 条记录进行融合评分。"
                 "查询中给出的项目线索与文本相关性很强。缺少可区分的线索时可能需要搜索向量图，"
                 "不能用这组混合查询的耗时估算只有自然语言输入的工作负载。")
    return lines


def compare_revisions():
    lines = [
        "\n## 线索与词项联合剪枝",
        "\n当某个编号或词项的完整倒排表包含在线索倒排表中，排在这条线索以外的记录就无法再靠它加分。"
        "引擎先评分稀有线索，再计算其他记录理论上能取得的最高分。只有第十名严格胜过上界时才直接结束。"
        "下面按相同种子和相同问题比较不同开发阶段，各轮机器负载不同，延迟差异不能完全归因于算法。",
        "\n| 数据 | 阶段 | 工作集 MiB | 可提前结束的混合查询 | P50 µs | P95 µs | P99 µs | Recall@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, name in (("1m", "100 万 × 32 维"), ("512", "10 万 × 512 维")):
        for stage, label in (("original", "仅线索上界"), ("bound", "线索与词项上界"),
                             ("loaded", "紧凑时间索引，并行构建负载")):
            stem = f"resident-{stage}-{size}"
            h, mem, rows = experiment(stem)
            row = next(t for t in rows if t["kind"] == "hybrid" and t["ef"] == 0)
            total = sum(row["plans"].values())
            lines.append(f"| {name} | [{label}](measurements/{stem}.jsonl) | "
                         f"{mib(mem['peak_working_set_bytes'])} | {row['plans'].get('clue_bound',0)}/{total} | "
                         f"{latency(row['latency'])} | {pct(row['recall_at_10'])} |")
    _, old, _ = experiment("resident-bound-1m")
    _, new, loaded = experiment("resident-loaded-1m")
    diff = old["peak_working_set_bytes"] - new["peak_working_set_bytes"]
    stress = next(r for r in loaded if r["kind"] == "semantic" and r["ef"] == 0)
    lines.append(f"\n百万条按时间顺序写入时，紧凑时间索引这轮的进程峰值工作集减少 {mib(diff)} MiB。"
                 f"并行构建期间纯向量 P95 达到 {stress['latency']['p95_us']/1000:.2f} 毫秒。"
                 "负载竞争对尾延迟影响很大，表内保留了这轮数据。")
    return lines


def client_results():
    api = load("api")
    tr = api["transport"]
    old, new = tr["batch"]["json"], tr["batch"]["f32"]
    assert tr["same_hits_and_scores"]
    lines = [
        "\n## Python 批量传输和目录路由",
        f"\n一批 {tr['rows']} 条、{tr['dimension']} 维预编码记录，在内存中采用 flat 存储。"
        f"每轮执行一次批量写入和一批 {tr['queries']} 条预编码查询，逐条比对 ID、分数和返回内容。"
        f"预热后交替运行 {tr['repeats']} 轮，两种传输的命中和分数完全一致。下表计时包含 Python 与 Rust 调用，单位为整批毫秒。",
        "\n| 输入 | 写入请求字节数 | 写入 P50 ms | 批量查询 P50 ms |",
        "|---|---:|---:|---:|",
    ]
    for name, key, values in (("JSON 数字", "json", old), ("二进制 f32", "f32", new)):
        lines.append(f"| {name} | {tr['apply_input_bytes'][key]:,} | {values['apply']['p50_us']/1000:.2f} "
                     f"| {values['search_many']['p50_us']/1000:.2f} |")
    route = api["routing"]
    parts = route["results"]
    lines.extend([
        f"\n路由实验含 {route['shards']} 个小分片，每片 {route['rows_per_shard']} 条。"
        f"按项目线索和部门标签查找，每次至少跳过 {parts['label_cold']['min_pruned']} 个分片。"
        "这里用小分片隔离目录、打开句柄、Python 调用等开销，不能推算大分片的冷加载时间。",
        "\n| 请求 | 次数 | P50 µs | P95 µs | P99 µs |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, name in (("label_cold", "轮换分片，首次访问"), ("label_hot", "重复访问已打开分片"),
                      ("latest", "取全库最新一条"), ("absent", "不存在的标签")):
        r = parts[key]
        lines.append(f"| {name} | {r['samples']} | {latency(r)} |")
    lines.append("\n[批量传输和路由原始结果](measurements/api.json)")
    return lines


def render():
    header, resources, results = experiment("resident-auto-1m")
    idx = header["stats"]
    assert resources and header["rows"] == 1_000_000
    text = [
        "# MemoryBatter 实测报告",
        "\n测试环境为 Windows x64、Intel Core i5-12400F、约 32 GiB 内存、Rust release 构建。"
        "本次实验使用本地合成记录和原创中文问题。机器同时运行其他任务，CPU 调度、缺页和磁盘负载会造成明显的尾延迟。"
        "以下是该环境下的实测值，无法据此承诺任意查询都在一毫秒内结束。",
        "\n## 百万条完整记录常驻内存",
        f"\n独立随机种子 {header['seed']}，{header['groups']:,} 个主题簇，{header['dimension']} 维预计算向量。"
        f"每类 {header['queries']} 条留出查询，各运行 {header.get('rounds',1)} 轮，前 8 次预热不计时。含正文、时间、双线索、标签、部分显式链接和向量。"
        f"默认图 m={idx['graph']['m']}、ef_construction={idx['graph']['ef_construction']}，"
        f"构建耗时 {header['build_s']:.1f} 秒。整个 Rust 进程峰值工作集 {mib(resources['peak_working_set_bytes'])} MiB，"
        f"其中向量和词法索引分别估算为 {mib(idx['vector_index_bytes'])} 与 {mib(idx['lexical_index_bytes'])} MiB。"
        "工作集还包括查询样本、结果和分配器，不能当作向量本身的大小。",
        "\n计时包围 Rust 的数据库检索调用，含过滤、建候选、融合排序和构造前十条结构化结果。"
        "模型编码、调用方生成输入以及 JSON 序列化另计。Recall@10 为自动模式结果与同一评分函数精确排序前十条的 ID 交集占比。"
        "首位一致率看第一个 ID 是否相同。图宽度列显示本组走向量搜索时的最大预算。",
        "\n" + search_table(results, 0),
        "\n[本轮逐配置结果](measurements/resident-auto-1m.jsonl) · [早期固定宽度对照](measurements/resident-baseline-1m.jsonl)",
        *depth_table(results),
        "\n## 图密度与搜索深度",
        "\n下表使用同一组百万条数据与 96 个查询比较两种图配置，种子为 93141。"
        "数据与上表独立。更密的图会增加构建开销和空间。固定图时，增大 ef 通常提高召回并增加耗时。",
        "\n| m | 构建宽度 | 峰值 MiB | ef | 纯向量 P50 µs | P95 µs | Recall@10 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("resident-baseline-1m", "resident-dense-1m"):
        h, mem, rows = experiment(name)
        graph = h["stats"]["graph"]
        for row in rows:
            if row["kind"] == "semantic" and row["ef"] in (96, 256, 384, 512):
                text.append(f"| {graph['m']} | {graph['ef_construction']} | {mib(mem['peak_working_set_bytes'])} "
                            f"| {row['ef']} | {row['latency']['p50_us']:,.1f} | {row['latency']['p95_us']:,.1f} "
                            f"| {pct(row['recall_at_10'])} |")
    text.extend([
        "\n[较密图原始数据](measurements/resident-dense-1m.jsonl) · [仅向量核心的独立实验](vector.md)",
        "\n## 高维向量与重复记忆",
    ])
    if (MEASUREMENTS / "resident-512.jsonl").exists():
        h, mem, rows = experiment("resident-512")
        text += [f"\n{h['rows']:,} 条记录，512 维，种子 {h['seed']}，每类 {h['queries']} 条独立查询，各运行 {h.get('rounds',1)} 轮。"
                 f"进程峰值工作集 {mib(mem['peak_working_set_bytes'])} MiB。"
                 "向量由合成簇加噪声生成，本节考察检索算法的规模与维度，不衡量语言理解。",
                 "\n" + search_table(rows, 0), "\n[高维原始数据](measurements/resident-512.jsonl)"]
    mixed = load("mixed-24576")
    text += [
        "\n另一组实验把 96 条原创中文记录的 BGE 向量复制到 32 个客户、8 个时期，共 24,576 条。"
        "每个查询需同时确定内容、客户及时间。各副本共享正文与向量，不能作为新的独立语义标签。"
        "前三列为预编码查询的原生耗时。最后一列比较自动模式和精确模式的前五名。",
        "\n| 组合 | P50 µs | P95 µs | P99 µs | 标注首位命中 | 标注前五命中 | Recall@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("soft", "客户线索和时间偏好"), ("hard", "客户与时间硬过滤"), ("joint", "软偏好加硬过滤")):
        r = mixed["cases"][key]
        text.append(f"| {label} | {latency(r['native'])} | {r['top1']}/{r['count']} | "
                    f"{r['top5']}/{r['count']} | {pct(r['recall_vs_exact_at_5'])} |")
    text += [
        "\n[重复语义数据结果](measurements/mixed-24576.json) · [10 万条 96 维混合测试](measurements/hybrid-100k.jsonl)",
        *compare_revisions(),
        "\n## 中文相关性",
        "\n使用本地量化中文 BGE，512 维。开发集用于选择基础权重。第一组留出集暴露了线性融合对改写问题的局限，随后加入自适应词法与编号处理。"
        "新盲测集在初版自适应规则固定后才首次评分，含 160 条记录、96 个自然改写问题和 24 个编号或名称问题。"
        "随后根据开发集错误补充了常见事件词表，下表为改动后在相同数据上的回归结果。每批编码 16 条，完整排序。"
        "命中按预先标注的相关记忆 ID 判断，MRR 为首个相关结果排名倒数的均值。",
        "\n| 数据集 | 方案 | 首位命中 | 前三命中 | 前五命中 | MRR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, name in (("dev", "开发集"), ("holdout", "第一组留出集"), ("blind", "新盲测集")):
        report = load("semantic-" + key)
        for profile, title in (("lexical", "词法"), ("semantic", "向量"), ("linear", "线性融合"), ("hybrid", "自适应融合")):
            r = report["profiles"][profile]
            text.append(f"| {name} | {title} | {r['top1']}/{r['count']} | {r['top3']}/{r['count']} | "
                        f"{r['top5']}/{r['count']} | {r['mrr']:.4f} |")
    blind = load("semantic-blind")
    parts = blind["profiles"]["hybrid"]["by_kind"]
    text += [
        f"\n新盲测集使用自适应融合时，编号或名称问题首位命中 {parts['identifier']['top1']}/24，"
        f"自然改写为 {parts['paraphrase']['top1']}/96。第一组留出集上，纯向量首位命中仍然更高。"
        "样本有限，真实业务准确率需另行标注评测。",
        "\n### 中文请求端到端耗时",
        "\n下表逐条请求新盲测集问题，返回 5 条。未缓存包含分词和模型推理，缓存命中只复用查询向量，仍然每次检索。"
        "两种方式均复用已打开的进程、模型和数据库。动态量化可能因批次差异令单条与批量结果略有不同。",
        "\n| 路径 | P50 µs | P95 µs | P99 µs |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("uncached", "首次编码"), ("cached", "命中编码缓存")):
        text.append(f"| Python 端到端，{label} | {latency(blind[key]['end_to_end'])} |")
        text.append(f"| 其中 Rust 检索，{label} | {latency(blind[key]['core'])} |")
    text += [
        "\n[开发集](measurements/semantic-dev.json) · [第一组留出集](measurements/semantic-holdout.json) · [新盲测集](measurements/semantic-blind.json)",
        *client_results(),
        "\n## 分片归档与容量",
        "\n每片存放同样格式的短文本、32 维随机向量、标签线索、时间和属性，最多常驻两片。"
        "时间窗口只命中一个分片，再按机组线索过滤并检索，返回 5 条，关闭正文与证据。"
        "下表包含 Python、路由和 Rust 返回开销。两轮测试的系统负载不同，第二轮也使用了新的快照读取和属性路由，差异不能全部归因于分片尺寸。",
        "\n| 分片数 × 每片记录 | 磁盘 GiB | 峰值 MiB | 冷打开 P50 ms | 热 P50 µs | 热 P95 µs | 热 P99 µs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("archive-20x50k", "archive-100x10k"):
        r = load(name)
        text.append(f"| {r['data']['shards']} × {r['data']['rows']:,} | {r['disk_bytes']/2**30:.3f} "
                    f"| {mib(r['peak_working_set_bytes'])} | {r['cold_single_shard']['p50_us']/1000:,.1f} "
                    f"| {latency(r['hot_single_shard'])} |")
    text += [
        "\n第二轮 100 个分片均通过快照打开。查询最新一条时只打开一片，查询不存在的属性值时跳过全部分片。"
        "跨度很大的查询可能需要逐片加载并合并，不能套用单片热查询的耗时。可使用 preload 提前加载常用分片。",
        "\n[20 片测量](measurements/archive-20x50k.json) · [100 片测量](measurements/archive-100x10k.json) · [归档接口](archive.md)",
    ]
    if (MEASUREMENTS / "archive-10m.json").is_file():
        r = load("archive-10m")
        c, params = r["catalog"], r["data"]
        assert c["live"] == 10_000_000 == params["rows"] * params["shards"]
        assert r["cold_single_shard"]["samples"] == c["shards_total"]
        assert params["graph"] == "flat" and params["wal_only"] and not c["snapshot_bytes"]
        text += [
            "\n### 一千万条实际写入与重开",
            f"\n这次实写 {c['live']:,} 条记录，{params['shards']:,} 个分片，每片 {params['rows']:,} 条。"
            f"每条带 {params['dimension']} 维浮点向量、ID、时间、正文、两条线索和属性。"
            "使用 flat 向量布局和仅保留日志的分片，最多常驻两片。每片 ID 在片内唯一，正文使用相同的短文本模板，"
            "向量由固定随机种子生成。此项测量容量和路由开销，不能代表长文和更高维语料的容量。",
            f"\n写入耗时 {r['build_seconds']/60:,.2f} 分钟，临时目录占用 {r['disk_bytes']/2**30:.3f} GiB，"
            f"Python 进程峰值工作集 {mib(r['peak_working_set_bytes'])} MiB。关闭归档后逐片首次查询，"
            f"{r['cold_single_shard']['samples']:,} 个分片全部命中预期分片。"
            f"最新一条访问 {r['latest_shards_searched']} 片，查询不存在的属性值时跳过 {r['missing_attribute_pruned']:,} 片。",
            "\n| 请求路径 | 样本数 | P50 µs | P95 µs | P99 µs |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in (("cold_single_shard", "冷分片，含日志恢复"),
                            ("hot_single_shard", "热分片，Python 端到端"),
                            ("hot_native_search_only", "热分片，Rust 核心")):
            p = r[key]
            text.append(f"| {label} | {p['samples']:,} | {latency(p)} |")
        text += ["\n本次千万条试验在加入标签布隆过滤器与最新记录目录索引前启动，使用已有的时间和属性裁剪。"
                 "新版本的标签摘要与目录索引成本另见上面的分片路由试验。磁盘数据存放在临时目录，测试后自动释放。"
                 "这里的千万条是已验证规模，实际容量还受可用磁盘、索引布局和内存约束。"
                 "[原始测量](measurements/archive-10m.json)"]
    text += ["\n## 参数试验与复测"]
    summary_path = MEASUREMENTS / "tuning-summary.json"
    if summary_path.exists():
        report = load("tuning-summary")
        text += [
            f"\n在开发期间另行执行了 {report['trials']} 次独立向量索引构建，每次比较 16 个搜索深度。"
            "每轮使用 384 个未写入索引的查询，并用精确点积求参考答案。搜索器在图密度、构建代价、内存、召回与 P95 之间筛选。"
            "下表仅列出至少两次独立种子复测、每次 Recall@10 均达到 99% 的候选。"
            "延迟为多次测量的中位数。这些参数只适用于相应的合成分布，不能替代用户数据校准。",
            "\n| 分布 | 行数 | 维度 | m | 构建宽度 | ef | 路径 | 最低召回 | P50 µs | P95 µs |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        for case, row in report["cases"].items():
            best = row["confirmed"]
            if not best or case.startswith("quick"):
                continue
            text.append(f"| {case} | {row['data']['rows']:,} | {row['data']['dim']} | {best['m']} "
                        f"| {best['ef_build']} | {best['ef']} | {best['mode']} | {pct(best['worst_recall'])} "
                        f"| {best['p50_us']:,.1f} | {best['p95_us']:,.1f} |")
        text += ["\n其中 diffuse 是无聚类随机向量，候选可能退化到精确扫描。原始结果含参数、种子、二进制摘要和每组分位数。"
                 "参见[试验汇总](measurements/tuning-summary.json)与[全量记录](measurements/tuning-trials.jsonl)。"]
    text += [
        "\n以下命令在项目根目录运行。先按 README 准备编码器。容量测量脚本使用可选依赖 psutil。"
        "复测百万级实验会持续使用本机 CPU、内存或临时磁盘空间。",
        "\n~~~powershell",
        "cargo build --release --locked --lib --bin mb --examples",
        "python -m pip install psutil",
        "python tools/evaluate_semantic.py --split blind --timing",
        "python tools/evaluate_mixed.py --accounts 32 --epochs 8 --rounds 5",
        "python tools/bench_api.py",
        'python tools/bench_resident.py --seed 674531 --queries 128 --rounds 5 --profiles "0:64,96:64,160:96,256:128,384:160,512:192,768:256" --output .bench/final-1m.jsonl',
        'python tools/bench_resident.py --rows 100000 --dimension 512 --groups 512 --seed 13791 --noise 1.7 --queries 128 --rounds 5 --profiles "0:64,48:32,96:64,128:96,192:96,256:128" --output .bench/final-512.jsonl',
        "python tools/bench_archive.py --shards 100 --rows 10000 --dimension 32 --rounds 1500 --max-open 2",
        "python tools/bench_archive.py --graph flat --wal-only --shards 1000 --rows 10000 --dimension 32 --rounds 3000 --max-open 2 --output .bench/archive-10m.json",
        '$until = (Get-Date).AddMinutes(30).ToString("yyyy-MM-ddTHH:mm:ss")',
        "python tools/tune_ann.py --until $until --queries 384",
        "~~~",
    ]
    (DOCS / "performance.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render()
