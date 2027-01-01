# 用图片查找文字和相关事件

[项目主页](../README.md) · [多格式建库](media.md) · [可运行的例子](../examples/image_to_text.py) · [查询结构](schemas/media-query.schema.json) · [结果结构](schemas/media-result.schema.json)

拿一张火箭发射的照片，先找描述相同画面的现场日志和解说字幕。日志标注了“远航计划”和“陈工”，同一项目的返程车票也就有了检索依据。前者来自图像与正文的向量相似度，后者来自用户已有的线索、标签或事件时间。两个步骤可以分别查看。

## 快速试用

在 Windows x64、CPython 3.12 上，从 [v0.3.0 发布页](https://github.com/Genhutao/AI-memorybatter/releases/tag/v0.3.0) 下载 wheel。在同一工作目录运行下列 PowerShell 命令。首次准备模型要联网，安装后在本机推理。使用源码或 ZIP 时按[安装指南](media.md)设置动态库和 Python 路径。

~~~powershell
python -m pip install ".\memorybatter-0.3.0-cp312-cp312-win_amd64.whl[vision,files]"
python -m memorybatter.prepare_vision
python -m memorybatter media --db .\journal.mbdb note "倒计时结束，运载火箭升空，地面白烟翻滚。" --source-id log --title 现场日志 --clue 远航计划 --timestamp 1700000000 --vision clip
python -m memorybatter media --db .\journal.mbdb note "车票已改签到明天早上。" --source-id trip --title 返程安排 --clue 远航计划 --timestamp 1700000360
python -m memorybatter media --db .\journal.mbdb search --image .\参考图.jpg --channel text --limit 1
python -m memorybatter media --db .\journal.mbdb search --image .\参考图.jpg --channel text --associate --association-window 600 --html .\关联.html --show-reference
~~~

把 `参考图.jpg` 换成自己的图像。参考图留在库外即可。也可用 `ingest .\资料 --vision clip --checkpoint` 创建文件库。默认的像素模式仅使用颜色和布局特征，不能按画面含义搜索正文。只做图文匹配不需要 BGE 或 OCR。

**没有现成素材时**，在源码或解压包根目录运行示例。需要上面准备好的 CLIP 权重与一个尚不存在的输出目录。

~~~powershell
python -m pip install "scikit-image==0.26.0"
python examples/image_to_text.py .\launch-demo
~~~

示例从本机 scikit-image 包读取一张照片，建库只写入 8 份文件和 1 条独立笔记。`index.html` 展示直接命中，`related.html` 还展示由日志关联到的表格、值班记录和交接单。`results.json` 含两个检索响应，便于逐条核对。报告只在本机生成，含来源路径和正文片段。加 `--show-reference` 或调用 `write_html(..., reference=...)` 才会嵌入查询图的缩略图。

## Python 接口

~~~python
from memorybatter import MediaDB, VisionEncoder

with MediaDB("field.mbdb", vision=VisionEncoder()) as db:
    db.index_notes([
        dict(source_id="field", title="现场日志", timestamp=1700000000,
             text="火箭离开发射塔，明亮的尾焰划过天空。", clues=["远航计划", "陈工"]),
        dict(source_id="trip", title="返程车票", timestamp=1700000360,
             text="陈工的返程车票改签到明早。", clues=["远航计划", "陈工"]),
        dict(source_id="home", title="家中", timestamp=1699000000,
             text="小猫趴在窗户旁晒太阳。"),
    ])
    v = db.image_vector("参考图.jpg")
    results = db.search(visual_vector=v, channel="text", association_window=600, limit=2)
    for hit in results["hits"]:
        print(hit["source"]["name"], hit["location"], hit["score"])
        evidence = hit["evidence"]
        if "cross" in evidence:
            span = evidence["cross"]
            print(hit["text"][span["start"]:span["end"]])
        if "association" in evidence:
            edge = evidence["association"]
            print(edge["via_name"], edge["shared_clues"], edge["delta_seconds"])
~~~

- 一次检索可直接用 `db.search(image="参考图.jpg", channel="text")`，也支持 Pillow 图像。用 `db.image_vector` 预先编码时，同一个向量可以重复提交给 `search` 或 `search_vectors`。向量必须由相同的视觉编码器生成。批量接口每组最多 16 个查询，支持各通道和按来源分组。额外关联使用单次检索。
- `index_note(text, source_id="...")` 保存单条笔记。`index_notes(records)` 批量写入独立笔记，每条至少需要 `text` 和唯一 `source_id`。一批最多 1,024 条，正文合计最多 64 MiB。每批在同一次事务中发布，失败保留整批旧内容。`batch_size` 仅控制内部编码分组。多次调用分别提交。
- 同 ID 再写会替换整条笔记及其标题、线索、标签和属性。未传 `timestamp` 时，新增笔记取当前 Unix 秒，修改笔记保留原事件时间。`db.read_note(id)` 还原重叠片段、核对摘要后返回原文，找不到时返回 `None`。CLI 对应 `note`、`read-note ID`。正文传 `-` 可从标准输入读取 UTF-8，避免把内容写进命令历史。
- 文件和笔记不能用同一 ID 相互覆盖。`db.delete(id)` 对文件只移除索引，对库内笔记会删除这份记忆，重要笔记请另做备份。笔记没有外部文件，`source.path` 为 `null`，`source.kind` 为 `note`。`stats()` 分别报告 `files`、`notes` 和 `sources`。写入第一条笔记时目录会记录新特性，旧客户端将拒绝打开。

## 选择检索范围

| 查询 | 结果 |
|---|---|
| `search(image=pic)` | 默认合并相似画面和相关正文。只有一种内容时使用可用通道 |
| `search(image=pic, channel="text")` | 以图搜文，等同于有图片时的 `channel="cross"`。包括独立笔记、文档正文、表格、字幕、转写和 OCR |
| `search(image=pic, kind="note")` | 只找库内直接写入的笔记。`kind="text"` 单独筛选 TXT、Markdown、日志等文本文件 |
| `search(image=pic, channel="visual")` | 只找相似图片、扫描页、内嵌图片或视频画面 |
| `search("蓝天下的火箭", image=pic)` | 把参考图与补充描述按 70% 和 30% 合成视觉查询，再按所选通道检索 |
| `search("项目验收", channel="text")` | 沿用正文词法和可选 BGE 检索。无图时不会启用以图搜文 |

文字要先能被提取。扫描页或截图需要在导入时启用 OCR，视频和录音需要可用字幕或转写，具体选项见[多格式指南](media.md)。文件名保留给检索过滤和展示，不送进正文向量编码器。画面本身没有正文时不会凭空生成描述。

`filter` 中的线索、标签、属性和事件时间，以及 `source_id`、`kind`、`extension`、`start_ms`、`until_ms` 对直接结果、关联起点和目标同时生效。要限定某个项目用 `filter={"all_clues":["远航计划"]}`，希望优先显示但保留其他匹配时可用 `clues=["远航计划"]`。`filter.contains` 在图文通道检查文件名和当前窗口的原文，位于另一窗口的关键词可能无法满足条件。`ids` 和 `exclude_ids` 使用结果中的片段 ID，展开后的每组最多 1,024 个窗口。正负样例反馈仅用于单独的原文或画面通道。


要同时满足一组项目和一组人员条件，可以使用 `filter={"clue_groups":[["远航计划","海湾计划"],["陈工","小王"]]}`。每组至少命中一个，组与组之间取交集。标签使用 `tag_groups`。命令行也支持重复传入分组。下面这条命令适用于已经标注这些线索的库。

~~~powershell
python -m memorybatter media --db .\journal.mbdb search --image .\参考图.jpg --channel text --clue-group 远航计划 海湾计划 --clue-group 陈工 小王 --tag-group 现场记录 解说
~~~

### 一份文件占满结果时

如果希望分别查看多份笔记或文件，使用 `group_by_source=True` 或 CLI 的 `--group`。默认按片段排名，同一份表格可能多次出现。分组后每个来源只保留其最高分片段，再按 `offset`、`limit` 分页。

纯图文检索在没有显式指定 `pool` 或额外软偏好时，会检查候选是否被单个大文件占据。如果该来源超过全库一半，其他来源总共不超过 2,048 个图文窗口，引擎可以保留大文件的直接匹配，再排除该来源补查其他文件。返回的 `stats.channels.other_sources` 记录这次补查。普通情况会扩大候选池。显式 `pool`、多个超大来源或融合排序仍可能受 10,000 条候选上限影响。需要逐个文件核实时可使用 `source_id` 和 `mode="exact"`。

## 如何判断一条结果为什么出现

`evidence.cross.features.semantic` 是检索所用图像向量和命中文字窗口的余弦值。`evidence.cross.start`、`end` 是返回的 `hit.text` 内从零开始的字符下标，右端不包含在内。若片段本身有 `location.char_start`，加上这个起点可获得在对应原始文本段内的位置。另有页码、工作表行号、视频或字幕起点等来源信息。多个重叠窗口只保留最佳匹配，公开 ID 仍指向原片段。

**默认只返回直接结果。** 打开 `associate=True` 或 `--associate` 后，会在其他来源中搜索共同线索和标签。再给出 `association_window=600` 或 `--association-window 600` 时，前后 600 秒内的事件也能独立提供关联依据，边界包含在内。时间窗口会自动启用关联。它增加一条检索途径，仍可返回窗口外有共同线索的记录。要严格限定时间请用 `filter.from` 和 `filter.until`，左闭右开。

即使指定 `channel="text"`，启用关联后也能借用库内匹配照片的标签，返回的仍全是带正文的片段。`stats.visual_seed_only=true` 表示本次画面检索只用于寻找起点。如果还加了 `kind="note"` 等硬条件，照片本身也无法通过这些条件，就只能从符合条件的正文中找起点。

1. 先从直接匹配中选择一个起点。优先考虑视觉前三名中余弦至少 0.80 的画面，其次考虑图文前三名中检索余弦至少 0.34 的正文。与最佳匹配差距在 0.04 以内时，优先采用标注过线索或标签的候选。没有合适起点就保留直接结果。
2. 按线索、标签和事件时间最多追加三次有界检索，每次取 24 至 128 个候选。在排序前排除同一来源，并将共享线索或标签与调用者的条件分别求交集。取回候选后再次检查，关联结果不会继续触发下一轮。若新增限制会超出对应字段的数量上限，则只能在取回后检查该项，可能漏掉较靠后的候选。
3. `evidence.association` 中的 `via`、`via_source`、`via_name` 标明起点片段、来源 ID 和标题。`shared_clues`、`shared_tags`、`within_window` 给出依据。`delta_seconds` 等于目标时间减起点时间，负值表示较早。`seed_score` 是关联起点得分，`base_score` 是目标加分前的分数，`boost` 只补足与起点分差的一部分。同一命中可以同时有直接证据和关联证据。

`stats.associated` 统计翻页和分组前的关联候选。关联开启时 `stats.exhaustive` 为假，即使 `mode="exact"` 也只保证每次单路搜索的精排。`score` 用于当前结果排序，不能解释成概率。库中没有合适记录时，最近邻检索仍可能返回不相关文字。可用 `min_score` 过滤弱匹配，按自己的数据设定阈值。例如单独的图文通道只传向量时，`min_score=0.68` 约等于要求余弦不低于 0.36。混合检索和关联加分后需要重新评估阈值。共同姓名或同一时间不能证明两份记录属于同一事件，程序不会从照片识别人物身份。建议导入时提供真实事件时间，文件默认使用修改时间，批量拷贝的文件可能共享这一时间。视频的 `start_ms` 等字段是媒体内部的毫秒位置。

## 模型、索引与校准

| 索引 | 作用 | 默认策略 |
|---|---|---|
| `text.mbdb` | 文件名、正文、词法、线索和可选 BGE | 启用 BGE 时默认 HNSW |
| `visual.mbdb` | 图片和视频帧，CLIP 的 512 维语义加 15 维 HSV 特征 | CLIP 画面用 HNSW，像素模式用 SQ4 |
| `cross.mbdb` | 用同一套 Chinese CLIP 的文本编码器处理正文，512 维 | SQ4 筛选，原始浮点向量复排 |

`db.image_vector` 的 CLIP 输出有 527 维。以图搜文会去掉颜色特征，BGE 即使维度相同也不会与图片比较。CLIP 正文编码按最多 64 个内容 token 分窗，窗口间重叠 16 个 token，独立保留原文位置。长文档会增加实际窗口数，容量规划请查看 `db.stats()["cross"]["live"]`。单个文件库的索引需要装入内存，新增图文向量和正文副本都会占用磁盘。大量替换或删除后可调用 `compact()`。

默认对每个正文窗口独立推理，使同一正文单条写入、批量写入和升级时的向量不受相邻记录影响。`VisionEncoder(passage_batch_size=4)` 可一次编码四个窗口，允许范围为 1 至 64。合批有助于提高建库吞吐量，动态量化可能使向量随同批内容略有变化，接近的排名也可能互换。`index_notes` 即使逐窗口推理也会共享写盘和提交开销。图像批量编码参数 `VisionEncoder(batch_size=4)` 与此独立。

**为什么有校准。** 当很多条记录使用相似模板时，图片可能普遍偏向语料中经常出现的表达。内置 Chinese CLIP 默认使用全库有效正文单位向量的均值 `μ`。对单位图像向量 `q`，先沿均值方向减掉一部分正投影，再归一化。

~~~text
α = clamp((窗口数 - 64) / 448, 0, 1) / 3
q' = normalize(q - α × max(q·μ, 0) × μ / (μ·μ))
~~~

不超过 64 个窗口、均值近零、投影非正或外部自定义编码器时跳过。`stats.cross_shift` 记录平均相似度的下降量，仅在跨通道融合时补偿量级。单通道纯向量分数约为 `(1 + cosine) / 2`，有其他软信号时还会参与联合排序。使用 `calibrate_cross=False` 或 `--raw-cross` 可关闭校准。首次需要均值时会扫描有效向量，此后增量更新。均值来自整个图文库，过滤不会重算子集均值。不同访问权限的数据应分库存放。

## 已有库如何升级

先关闭写入程序并备份整个文件库目录，原始文件另存。示例中的 `old.mbdb` 代表旧库，备份目录必须是新路径。

~~~powershell
python -m memorybatter media --db .\old.mbdb stats
Copy-Item -LiteralPath .\old.mbdb -Destination .\old-backup.mbdb -Recurse -ErrorAction Stop
python -m memorybatter media --db .\old.mbdb upgrade
python -m memorybatter media --db .\old.mbdb stats
~~~

- **旧 CLIP 库**会显示 `can_upgrade=true`。普通打开不改变索引格式。运行 `upgrade` 或 `db.enable_cross_modal()` 后，用原文索引里的片段补建图文向量，保留原始 ID。即使原文件不在也可执行。缺失的 OCR 或字幕需要从原件重新提取。
- **像素库或无视觉库**需要使用新目录，从原件执行 `ingest ... --vision clip`。直接写入的笔记可用 `read_note` 取出正文后写入新库，迁移时保留标题、时间和标签。已有 `MemoryDB` 和 `Archive` 与文件库目录相互独立。
- 升级成功后保存新格式，旧客户端会拒绝打开。需要回退请重新打开升级前的备份。中断后可再次运行同一升级命令，已完成时返回 `upgraded=false`。任何只读查询都不会自动升级旧库。新 CLIP 库若希望省掉额外建库成本，可在首次导入使用 `cross_modal=False` 或 `--no-cross-modal`。


## 实测与复现

这些测试衡量两个不同问题。目标文字在图片查询中排第几，取决于模型、内容和标注。SQ4 返回的前五名与相同查询向量的浮点全量搜索有多少交集，衡量的是索引召回。后者即使达到 100%，前者仍可能失败。

- **第一组**有 16 张参考图，每张配一条手写中文目标和两条其他描述。48 条正文随机打散后写入编号文件，覆盖 TXT、Markdown、HTML、CSV 和 SRT。大库另加 9,952 或 99,952 行固定种子生成的任务记录，放在同一份 CSV，每行是一个可检索片段。
- **第二组**另选 12 张图片，使用独立的 36 条手写正文和另一种干扰文本模板。一万条库的干扰项为 CSV 行。十万条库的 99,964 个干扰项为独立笔记，各自有 ID、标题、活动线索和分类标签。图文编码时按四个窗口合批。第一组和第二组的一万条默认配置均采用单窗口推理。
- 参考图从本地已安装软件包的示例数据中读取，全部留在库外。另将每张图四边各裁掉约 1/16，等比缩小至最长边不超过 192 像素，以 JPEG 质量 70 重新编码。原图和裁剪图来自同一样本。全部记录的事件时间设为同一个值，测图文相关性时不附查询文字、标签或时间提示，也不开启关联。数据规模主要来自模板干扰项。手写标注和图片数量有限，不能据此推断任意个人资料库上的准确率。
- 本机为 Windows x64、Intel Core i5-12400F、32 GiB 内存、CPython 3.12.10、Rust release 构建，模型在 CPU 上运行。每组都持久化、关闭后重开，预热模型，关闭检索结果缓存。图片耗时从已解码的 Pillow 图像开始，模型已加载，清空向量缓存后每图查询一次。预计算路径复用图像向量，单次取前五名，包含 Python 调用、条件处理和结构化结果返回。每组重复 24 轮。批量数据仅计完整的 16 张一组，报告整批耗时除以 16。表中各列的单位分别标注。

### 目标文字命中情况

| 窗口数与样本 | 原图首位 | 原图前三 | 裁剪图首位 | 裁剪图前三 | 关闭校准后的首位命中，原图 / 裁剪图 | 索引召回@5 |
|---|---|---|---|---|---|---|
| [48，第一组](measurements/cross-48.json) | 16/16 | 16/16 | 15/16 | 16/16 | 16/16、15/16 | 100% |
| [1 万，第一组](measurements/cross-10k.json) | 14/16 | 16/16 | 14/16 | 15/16 | 8/16、10/16 | 100% |
| [1 万，第二组](measurements/cross-10k-holdout.json) | 12/12 | 12/12 | 12/12 | 12/12 | 11/12、11/12 | 100% |
| [10 万，第一组](measurements/cross-100k.json) | 14/16 | 15/16 | 14/16 | 15/16 | 7/16、9/16 | 100% |
| [10 万，第二组](measurements/cross-100k-notes.json) | 12/12 | 12/12 | 12/12 | 12/12 | 10/12、11/12 | 100% |

每个样本的目标句、首位结果、排名、余弦和关闭校准时的对照均见上表链接。原始余弦对照使用未校准向量全量搜索。仅改变正文编码批次也会影响个别名次。在一万条第一组中，[四窗口合批](measurements/cross-10k-batch4.json)的原图首位为 15/16，逐窗口为 14/16，前三均为 16/16。

**失败样本也要看。** 第一组十万条中，火箭原图被多条出现“望远镜”的任务挤出前五名，模糊时钟的裁剪图最接近一条描述雨滴的文字，草地两版都把贝壳排在第一。可以用已知信息缩小搜索范围。给火箭原图添加“发射现场”这条描述后，目标回到首位。这次有提示的查询单独验证，未计入表中。

在同一组使用 `group_by_source=True` 时，目标来源 32/32 进入前五。评测分别在 49 个来源内用全量浮点检索取最佳片段，再按分数和同分规则排序。32 次分组检索都返回了五个不同来源，前五片段和顺序也都与该对照一致。27 次用到了补查，分组单查中位数为 1,006.5 μs。由于干扰行集中在一份 CSV 中，分组对此组尤其有效。独立笔记各有不同的来源 ID，分组不会合并这些笔记。

### 延迟和容量

| 窗口数与样本 | 单查 P50 / P95 / P99，μs | 引擎 P50，μs | 16 张合批每张 P50，μs | 含图像编码 P50，ms |
|---|---|---|---|---|
| 48，第一组 | 150 / 344.4 / 455.6 | 12.3 | 112.9 | 143.0 |
| 1 万，第一组 | 320.8 / 881.9 / 1871.7 | 119.4 | 223.2 | 156.7 |
| 1 万，第二组 | 278.7 / 451.2 / 534.7 | 100.1 | 174.5 | 139.1 |
| 10 万，第一组 | 776.1 / 1062.2 / 1186.8 | 491.1 | 317.3 | 127.6 |
| 10 万，第二组 | 913.1 / 1263.5 / 1445.3 | 609.5 | 335.3 | 131.6 |

十万条第一组的[原始建库记录](measurements/cross-100k-build.json)含 49 个文件、100,000 个可检索片段，占用 618.5 MiB。用发布版在同一份库上开启两个独立进程依次复测，[单线程](measurements/cross-100k-serial.json)单查 P50 为 1271.4 μs，[最多四线程](measurements/cross-100k.json)为 776.1 μs。32 个查询的前五名 ID 及分数摘要一致，实际排序与全量浮点检索一致的有 32/32。

十万条第二组的[原始建库记录](measurements/cross-100k-notes-build.json)含 100,000 个独立来源，占用 724.8 MiB。重新打开用时 1.295 秒。24 次查询中有 24 次前五名顺序和全量检索一致。所有 99,964 条笔记都按 ID 读回并与生成原文核对。磁盘用量按数据库目录文件大小合计，未计模型和原文件。两组十万条均在建库任务结束后用同库复测，较小库在其他任务运行时测量。具体耗时会随负载变化。第二组建库后首次单查 P50 为 1077.1 μs，当时还有另一项 CPU 建库任务，[并发建库期间复测](measurements/cross-100k-notes-concurrent.json)为 863.8 μs。

再给第二组加上笔记类型、两个可选活动、两个可选分类及事件时间范围。线索与标签两项都要满足，时间范围在这组同时间数据上不会额外缩小范围。每条查询有 67 个符合条件的来源，逐个比对独立计算的 ID 集合。576 次预计算向量查询的中位数为 247.2 μs，P95 为 406.8 μs。

### 批量写入

96 条带标题、时间、属性、线索和标签的笔记，在本机[启用 CLIP](measurements/notes-clip.json)时逐条提交用时 24.742 秒，同一事务写入用时 1.940 秒。后者约快 12.8 倍。这里保持默认逐窗口推理，主要节约的是事务和持久化次数。[不启用神经模型](measurements/notes-no-model.json)时同组数据分别为 20.140 秒和 0.193 秒。计时包含写入和提交，不包含模型预热、重开及逐条读回校验。存储设备和其他写入负载会显著影响这个结果。

### 复现命令

从源码或 Windows 压缩包根目录运行，先准备 `files`、`vision` 依赖及本地 CLIP 权重。[评测脚本](../tools/evaluate_cross_modal.py)给出了完整样本、答案、模板和随机种子。第一组仅需 scikit-image。第二组还需要另外三个包自带的样本文件，脚本通过包元数据查找文件，不加载这些包的推理模型。建议用独立测试环境，测试图片和模型权重都没有打包到项目中。

~~~powershell
python -m pip install "scikit-image==0.26.0"
python tools/evaluate_cross_modal.py --rounds 24
python tools/evaluate_cross_modal.py --rounds 24 --extra 9952
python tools/evaluate_cross_modal.py --rounds 24 --extra 9952 --batch-size 4
python tools/evaluate_cross_modal.py --rounds 24 --extra 99952 --keep .bench/sample-main --output .bench/build.json
$env:MEMORYBATTER_SQ4_THREADS="1"
python tools/evaluate_cross_modal.py --rounds 24 --extra 99952 --replay .bench/sample-main --output .bench/serial.json
$env:MEMORYBATTER_SQ4_THREADS="4"
python tools/evaluate_cross_modal.py --rounds 24 --extra 99952 --replay .bench/sample-main --output .bench/parallel.json
python -m pip install --no-deps "scikit-learn==1.8.0" "matplotlib==3.11.1" "ultralytics==8.4.104"
python tools/evaluate_cross_modal.py --holdout --rounds 24 --extra 9964
python tools/evaluate_cross_modal.py --holdout --rounds 24 --extra 99964 --inline --batch-size 4 --keep .bench/sample-notes
python tools/evaluate_cross_modal.py --holdout --rounds 24 --extra 99964 --inline --batch-size 4 --replay .bench/sample-notes --output .bench/notes.json
Remove-Item Env:MEMORYBATTER_SQ4_THREADS
python tools/bench_notes.py --clip --count 96 --group 96
python tools/bench_notes.py --count 96 --group 96
~~~

`--keep` 只接受新建的测试目录。默认临时目录会自动清理。`--replay` 在同一个合成库上重测，要求建库参数保持一致。每次新建库都会生成新的片段 ID，因此只有同库的 `rank_and_score_digest` 才能直接比较。该摘要覆盖所有原图和裁剪图的前五名 ID 与分数。单条与批量结果不一致时脚本会报错。机器、线程数、冷热状态和后台负载会影响延迟。
