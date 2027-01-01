# MemoryBatter

MemoryBatter 是一个本地记忆检索库。可以用一张照片找出相关日记、字幕和会议记录，用中文找到照片，或用截图定位视频中的画面。Rust 核心支持向量、词法、线索、链接和时间联合排序。Python 提供多格式解析、本地模型和批量导入。查询过程无需调用在线服务。

适合需要同时回答“说了什么、与谁有关、什么时候发生、为什么命中”的本地应用。每条结果包含原始 ID、分数、时间与命中证据，查询统计会说明实际采取的检索路径。先看[实测报告](docs/performance.md)了解微秒级热查询的适用条件、独立问题命中率、分片容量和冷加载开销。

[下载 Windows x64 压缩包与 Python 3.12 安装包](https://github.com/Genhutao/AI-memorybatter/releases/tag/v0.3.0) · [以图搜文](docs/cross-modal.md) · [多格式检索](docs/media.md) · [检索参数](docs/query.md) · [性能与容量](docs/performance.md) · [GPL-3.0-only](LICENSE)

## 图片、视频与文件检索

`MediaDB`、`MemoryDB` 和 `Archive` 共用 Rust 检索引擎，各自使用独立的数据库目录。新建文件库时选 `--vision clip`，即可双向检索图像和中文正文。不准备模型也可以按颜色、图像布局、文件名、正文、时间和线索搜索。

| 输入 | 可以查什么 | 定位信息 |
|---|---|---|
| 照片、手机 HEIC、截图、动图、多页 TIFF | 中文描述、相似图片、颜色、OCR 文字 | 文件、页码或帧时间 |
| MP4、MOV、MKV、WebM 等视频 | 画面、字幕、屏幕文字、可选语音转写和画面对齐 | 帧号、毫秒位置 |
| PDF、EPUB、DOCX、PPTX、XLSX 与 OpenDocument | 正文、扫描页、内嵌图片、表格内容 | 页码、章节、段落、幻灯片、工作表和行 |
| TXT、Markdown、CSV、HTML、JSON、代码 | 文件名、原文、语义、编号 | 行号、片段位置 |
| 库内文字笔记 | 以图搜文、中文语义、线索、标签、事件时间 | 笔记 ID、行号和命中文字范围 |
| WAV、MP3、FLAC 等录音 | SRT、VTT 或本地语音转写 | 片段起止毫秒 |

下面在 Windows x64 的 CPython 3.12 环境安装发布页的 wheel。把 `.\素材` 替换成要检索的本机文件夹。首次准备模型需要联网。后续搜索自动识别建库时的模型设置。

~~~powershell
python -m pip install ".\memorybatter-0.3.0-cp312-cp312-win_amd64.whl[files,vision,semantic,ocr,heif]"
python -m memorybatter.prepare_vision
python -m memorybatter.prepare_encoder
python -m memorybatter media --db .\media.mbdb ingest .\素材 --vision clip --semantic --ocr --align-captions --checkpoint
python -m memorybatter media --db .\media.mbdb search "火箭发射的画面" --limit 6 --html .\结果.html
python -m memorybatter media --db .\media.mbdb search --image .\参考图.jpg --channel text --limit 5
python -m memorybatter media --db .\media.mbdb search --image .\参考图.jpg --channel visual --kind video --start-ms 5000
~~~

使用源码或解压包时，先按下节构建或使用随包动态库，再执行 `python -m pip install -r python/requirements-media.txt` 和 `$env:PYTHONPATH="$PWD\python"` 代替上面的 wheel 安装命令。录音转写依赖单独安装，详见[文件库指南](docs/media.md)。HTML 预览仅在显式指定新文件时生成，包含本机路径和缩略图。

### 用图片找到独立文字

v0.3.0 可用一张从未入库的照片查询纯文字库。比如，发射现场照片可以找到讲火箭升空的字幕，再通过现场日志里标注的项目、参与人和事件时间，找到只写了返程车次的表格。直接语义命中记录在 `evidence.cross`，额外关联的依据记录在 `evidence.association`。关联需要显式启用，时间相近只能作为线索。

可以直接用 `db.index_note("火箭升空，地面腾起白烟。", source_id="log-1", clues=["远航计划"])` 写入笔记，也可以用 `db.index_notes(records)` 批量写入不同 ID、线索和时间的记录。库内笔记用 `db.read_note("log-1")` 取回原文，不需要外部文件。

要联立多组线索，可传入 `filter={"clue_groups":[["远航计划","海湾计划"],["陈工","小王"]]}`，每条结果都要命中一个项目和一位人员。还可以叠加时间范围、标签分组、文件类型和来源条件。

下面复用上面创建的库。单纯以图搜文只需要 `VisionEncoder`。这里传入 `Encoder` 是为了和建库时选择的 `--semantic` 保持一致。

~~~python
from memorybatter import Encoder, MediaDB, VisionEncoder

with MediaDB("media.mbdb", encoder=Encoder(), vision=VisionEncoder()) as db:
    v = db.image_vector("参考图.jpg")
    direct = db.search(visual_vector=v, channel="text", limit=5)
    related = db.search(visual_vector=v, channel="text", association_window=600, limit=8)
    for hit in related["hits"]:
        print(hit["source"]["path"], hit["location"], hit["text"], hit["evidence"])
~~~

旧版 CLIP 库需要先关闭并完整备份，再运行 `python -m memorybatter media --db .\media.mbdb upgrade`。升级使用已存正文，旧版无法打开升级后的库。像素库或无视觉库请从原件另建 CLIP 库。

[以图搜文指南与实测](docs/cross-modal.md) · [独立文字与关联演示](examples/image_to_text.py) · [多格式示例](examples/media_demo.py) · [多格式查询 Schema](docs/schemas/media-query.schema.json) · [多格式结果 Schema](docs/schemas/media-result.schema.json) · [多格式实测](docs/media-performance.md)

批量以图搜图可先使用 `db.image_vector(path)` 编码，再调用 `db.search_vectors(vectors, channel="visual", limit=5)`。像素库默认用 SQ4 压缩数据选候选，再按原始浮点余弦复排。开启 `--align-captions` 后，`--image 参考.jpg --channel visual --contains XZ-97` 能把画面与该时刻的字幕、转写或 OCR 内容联合筛选。视频按间隔与切镜抽帧，短暂出现的内容可能漏检。

**以图搜文实测**　在 i5-12400F 上，两组十万条库中，预计算向量查前五名的中位数为 776 和 913 微秒，P95 为 1.06 和 1.26 毫秒。包含未缓存的图片编码时，中位数约为 128 至 132 毫秒。第一组 16 张原图有 14 张把目标正文排在第一，第二组为 12/12。样本有限，干扰项主要由模板生成。详见[逐图结果、失败样本与复现命令](docs/cross-modal.md#实测与复现)。

## 在本机运行

Windows x64 压缩包已带命令行程序与动态库。解压后进入 MemoryBatter 目录，可直接运行 `python examples/demo.py`。不使用 Python 时，在 PowerShell 里执行以下命令，逐行查看写入和查询返回的 JSON。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content -Encoding utf8 examples/demo.jsonl | .\target\release\mb.exe --dim 3
~~~

也可以在 Windows x64 的 CPython 3.12 环境中，从安装包所在目录运行 `python -m pip install .\memorybatter-0.3.0-cp312-cp312-win_amd64.whl`。安装包内含动态库，无需本机编译。只下载了 wheel 且需要中文语义检索时，用下面的命令一次装好额外依赖并准备本地模型。

~~~powershell
python -m pip install ".\memorybatter-0.3.0-cp312-cp312-win_amd64.whl[semantic]"
python -m memorybatter.prepare_encoder
python -m memorybatter.prepare_encoder --check
~~~

从 wheel 安装时，默认模型目录在运行命令的当前目录下。跨目录使用时，可先将 `MEMORYBATTER_MODEL_DIR` 设为固定的模型文件夹，准备和检索时使用同一设置。

从源码运行时，在项目根目录的 PowerShell 执行以下命令。已构建过发布版时，可以从第二行开始。

~~~powershell
cargo build --locked --release
python examples/demo.py
python examples/demo.py --semantic
~~~

前两个 Python 示例默认使用内存库。添加 <code>--db .\my-demo.mbdb</code> 可保存到独立目录。首次用中文模型时使用新的库目录，模型维度为 512，不带模型的示例维度为 0。JSONL 示例的三维向量只作接口演示。

从新环境构建需要 Rust 1.90 或更新版本、对应的本地链接器，Python 客户端要求 Python 3.10 或更新版本。可直接设置 <code>$env:PYTHONPATH="$PWD\python"</code> 使用源码，或执行 <code>python -m pip install .</code> 安装带本机动态库的包。装有 Rust 库的机器可通过 <code>MEMORYBATTER_LIBRARY</code> 指定 DLL、SO 或 dylib 的绝对路径。

使用源码或解压包时，启用中文语义编码需要以下准备工作。下载脚本校验文件大小和 SHA-256，运行查询时只读取本地模型。模型文件不会进入 Git 或 Python 安装包。

~~~powershell
python -m pip install -r python/requirements-encoder.txt
python tools/prepare_encoder.py
python tools/prepare_encoder.py --check
~~~

## 一次导入，直接查询

下面用随仓库提供的中文样本建库。安装 Python 包后可省略第一行。示例使用独立演示目录，运行前需按上节准备中文模型。

~~~powershell
$env:PYTHONPATH = "$PWD\python"
python -m memorybatter --db .\notes.mbdb --semantic ingest data/semantic_memories.jsonl --checkpoint
python -m memorybatter --db .\notes.mbdb --semantic search "工作用的笔记本弄丢了怎么处理？" --limit 3
python -m memorybatter --db .\notes.mbdb --semantic stats
~~~

导入格式为 UTF-8 JSONL，每行一个[记忆对象](docs/schemas/memory.schema.json)。已有向量时，把各条命令中的 `--semantic` 换成 `--dim 512` 等实际维度。仅做词法和线索查询时可去掉它。搜索支持 `--clue`、`--require-clue`、`--tag`、`--from`、`--until`，也可以用 `--options query.json` 传入[完整查询](docs/schemas/query.schema.json)。命令输出的 `result` 与 Python 返回对象一致。高频请求应在应用内复用已打开的实例，逐次启动进程会反复加载模型和索引。

导入默认每 1,024 条提交一次。可用 `--batch-size` 调整，失败信息会列出之前成功的批次与记录数。同一批内的 ID 必须唯一，跨批的相同 ID 会被后来的整条记录替换。重新导入整个文件会产生旧版本。

## 接入 Python

~~~python
from memorybatter import Encoder, MemoryDB

encoder = Encoder()
with MemoryDB("personal.mbdb", encoder=encoder) as db:
    db.apply(upsert=[
        {"id": "release", "text": "小林把青鸟的上线日期改到了下周一。",
         "timestamp": 1735700400, "clues": ["青鸟", "小林"], "tags": ["会议"],
         "attrs": {"组": "产品"}, "links": ["acceptance"]},
        {"id": "acceptance", "text": "发布前还需要完成登录页验收。",
         "timestamp": 1735704000, "clues": ["青鸟", "登录页"], "tags": ["任务"],
         "attrs": {"组": "产品"}},
    ])
    result = db.search(
        "谁调整了发布时间？",
        clues=["小林"],
        filter={"all_clues": ["青鸟"], "from": 1735689600, "until": 1735776000},
        near={"at": 1735700300, "half_life": 3600},
        limit=3,
    )
    for hit in result["hits"]:
        print(hit["id"], hit["score"], hit["evidence"])
    print(result["stats"])
    db.checkpoint()
~~~

复用同一个数据库和编码器实例。已有向量时使用 <code>MemoryDB(dimension=512)</code>，在写入和搜索时传 <code>vector</code>。同库向量必须来自相同模型与预处理方式，系统检查维度，无法自动判断两种等维嵌入是否兼容。只做词法、线索、链接和时间检索可以直接使用 <code>MemoryDB()</code>。

大批量写入可使用 `db.ingest(records, batch_size=1024)`，其中 records 可以是生成器。单次原子提交使用 `db.apply(upsert=records, delete=ids)`。同一版本的一组查询可用 `db.search_many(queries)`。批量操作自动传输连续的 f32 向量矩阵，保留每条记录原有的位置和可选向量。

## 查询选择

| 目标 | 示例 |
|---|---|
| 时间窗口内最近十条 | <code>db.search(filter={"from": start, "until": end})</code> |
| 同时满足多个线索 | <code>db.search(filter={"all_clues": ["青鸟", "小林"]})</code> |
| 任意一个标签，排除另一类 | <code>db.search(filter={"any_tags": ["会议", "邮件"], "exclude_tags": ["作废"]})</code> |
| 多线索加权与时间偏好 | <code>db.search(clues=["青鸟", "小林"], near={"at": t, "half_life": 86400})</code> |
| 原文必须含有指定编号 | <code>db.search(filter={"contains": ["LT-27"]})</code> |
| 双向查找直接链接 | <code>db.search(related_to=["release"], expand=False)</code> |
| 以记忆为正负样例 | <code>db.search(feedback={"positive": ["release"], "negative": ["other"]})</code> |
| 精确计算所有符合条件的记录 | <code>db.search("发布时间", mode="exact")</code> |
| 增加近似搜索深度 | <code>db.search("发布时间", ef=384, candidates=128)</code> |
| 读取、更新、删除 | <code>db.get("release")</code>、<code>db.upsert(record)</code>、<code>db.delete("release")</code> |

时间统一使用 Unix 秒。<code>filter</code> 内为必须满足的条件，<code>clues</code> 和 <code>near</code> 参与排序。只带过滤条件时按时间从新到旧返回。<code>mode="auto"</code> 在小集合精排和多路候选之间选择，<code>mode="fast"</code> 优先控制候选量，<code>mode="exact"</code> 可用来建立全量排序基准。精确模式保证按当前评分规则搜索，不能保证语义理解一定正确。

## 容量与延迟

在 i5-12400F 的 Windows x64 机器上，100 万条合成记录常驻内存，向量为 32 维。每类 128 个查询，各运行 5 轮。下表包含 Rust 检索及前十条结果的构造，使用预计算向量。Recall@10 以同一评分规则的全量排序为参照。

| 查询 | P50 | P95 | Recall@10 |
|---|---:|---:|---:|
| 按时间取最新记录 | 13.0 µs | 24.1 µs | 100% |
| 两条线索 | 24.8 µs | 46.5 µs | 100% |
| 向量、文本、线索和时间硬过滤 | 123.3 µs | 249.7 µs | 100% |
| 向量、文本和线索 | 220.3 µs | 462.7 µs | 100% |
| 向量、文本、线索和时间偏好 | 248.0 µs | 673.7 µs | 100% |
| 纯向量 | 604.4 µs | 1,046.8 µs | 99.38% |

混合查询中项目线索对筛选非常有效。另测 120 道原创中文标注问题时，自适应融合首位命中 98 道，前五命中 117 道。单条中文请求首次编码的端到端 P50 为 9.07 ms，查询向量已缓存时为 209.5 µs。语义评测库含 160 条记录，规模与上表不同。

容量测试实际写入了 **1,000 万条**带 32 维向量的短记录，分成 1,000 个分片，关闭后逐片重开并验证命中。仅保留日志、最多打开两片时，测试目录约 3.03 GiB，进程峰值工作集 49.7 MiB。这个数字适用于该分片策略与样本长度，不能当作一千万条常驻内存的开销。

- 热索引常驻内存，单库内部使用 u32 行号。更新产生旧版本，行号上限、物理内存、文本长度、向量维度和图密度都会限制容量。<code>db.stats()</code> 里能查看行数、旧版本和索引字节估计。
- <code>db.checkpoint()</code> 保存加速下次打开的快照。提交批次时已经写入并同步日志。大量更新或删除后使用 <code>db.compact()</code> 回收旧数据，需预留新旧两份索引的内存和磁盘空间。
- 对于超过内存的历史库，可用 <code>Archive</code> 按时间或业务域封存多个分片，限制常驻分片数。冷加载和跨片查询会增加延迟。详见[归档与容量](docs/archive.md)。
- 普通 `MemoryDB` 默认使用 HNSW。小分片和选择性很强的查询也可用 `graph="flat"`，仅保存完整浮点向量，按条件精确打分。`graph="sq4"` 可用四位压缩特征先选候选，再用浮点向量复排。对大规模无过滤向量查询，逐条扫描的耗时会随记录数增大。
- 热查询、首次语义编码、冷启动和全量扫描要分开计时。硬件负载和数据分布会影响尾延迟。查看[实测与复现](docs/performance.md)了解不同条件下的速度、召回率和内存成本。

## 用自己的问题校准检索参数

用一批具有代表性的查询，按精确排序的前十名计算召回率。在平均召回达到目标的配置中，选择实测 P95 最低的一组。校准只读取本地库，结果需要显式传给后续查询。

~~~python
from memorybatter import calibrate

with MemoryDB("personal.mbdb", encoder=encoder) as db:
    samples = [{"text": "发布变更"}, {"clues": ["青鸟"], "text": "谁负责验收"}]
    report = calibrate(db, samples, k=10, recall_target=0.99, rounds=3)
    print(report["profiles"])
    result = db.search("项目进度", **report["recommended"])
~~~

示例只演示调用方式。生产校准建议覆盖不同时间段、长尾词、热门线索和多种过滤选择率。校准时不要写入同一库，版本发生变化会中止测量。使用另一批未参与校准的查询复核推荐参数。这里的召回率衡量近似检索能否复现精确排序，中文语义是否符合真实需求仍要看独立相关性标注。

## 用标注结果选择融合权重

当你知道哪些记录真正相关时，可用 `fit_ranking` 对比不同的线索、时间、词法和链接权重。它在训练问题上按 nDCG@k 选择设置，另列独立验证结果。验证退步时可以保留默认设置。它不自动更改数据库或长期保存标注。下面延用前文中已经写入两条记忆的数据库。

~~~python
from memorybatter import fit_ranking

with MemoryDB("personal.mbdb", encoder=encoder) as db:
    report = fit_ranking(
        db,
        [{"query": {"text": "谁修改了上线日期？", "clues": ["小林"]},
          "relevant": {"release": 3}}],
        validation=[{"query": {"text": "登录页还要做什么？"}, "relevant": ["acceptance"]}],
        k=2,
    )
    print(report["recommended"], report["validation"])
~~~

`relevant` 可以是相关 ID 列表，也可以是 ID 到 1 至 5 级相关度的映射。每个候选配置都用全量评分，适合离线校准。验证后将选定的配置作为 `db.search(text, **settings)` 的参数。临时纠偏可直接用[正负样例反馈](docs/query.md)。

## 参考与验证

- [查询参数、评分、返回结构与持久化](docs/query.md)
- [记录 Schema](docs/schemas/memory.schema.json) · [查询 Schema](docs/schemas/query.schema.json) · [结果 Schema](docs/schemas/search-result.schema.json)
- [语义模型与独立评测数据](docs/semantic.md) · [词法模块](docs/lexical.md) · [向量索引](docs/vector.md)
- [Rust 示例](examples/quickstart.rs) · [Python 示例](examples/demo.py) · [命令行请求](examples/demo.jsonl) · [C 接口](include/memorybatter.h)

~~~powershell
cargo test --release --locked
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked
python -m pip install pytest jsonschema
python -m pytest -q
python tools/generate_schema.py --check
python tools/evaluate_semantic.py --timing
python tools/evaluate_mixed.py
~~~

多格式的可选集成测试还需要 `python/requirements-media.txt` 中的包和本地模型，完整评测依赖见[多格式实测](docs/media-performance.md)。Windows 原生分发包含[第三方组件声明](docs/THIRD_PARTY_NOTICES.txt)。模型和 Python 可选依赖按需另行安装。

请把数据库放在应用独占的可信目录。文件以明文保存，校验和用于发现意外损坏。多个线程可共享一个句柄，同一目录不支持多个进程同时打开。需要账号隔离或访问授权时，应用层应分库并控制目录权限。

## 许可证

MemoryBatter 的原创代码采用 [GNU 通用公共许可证第 3 版](LICENSE)，仅限第 3 版（[GPL-3.0-only](https://spdx.org/licenses/GPL-3.0-only.html)）。本项目未授权自动适用后续版本。

可在[发布页](https://github.com/Genhutao/AI-memorybatter/releases)按版本获取对应源码。Windows 压缩包内含源码和构建脚本，Python wheel 的元数据提供对应版本的源码链接。随包分发的第三方组件保留[各自的许可声明](docs/THIRD_PARTY_NOTICES.txt)。另行下载的模型和依赖适用各自的许可条款。
