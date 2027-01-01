# 多格式记忆检索

__MediaDB__ 使用独立目录管理图片、视频、音频和文档。原始文件留在原处，库内持久化正文片段、OCR、转写、索引向量和来源信息。检索不要求原文件仍在线，查看原图、核对内容和生成缩略图时需要文件仍在原处。

[返回项目说明](../README.md) · [命令行与 Python 示例](#建立文件库) · [以图搜文与关联检索](cross-modal.md) · [多格式实测](media-performance.md) · [媒体查询 Schema](schemas/media-query.schema.json) · [媒体结果 Schema](schemas/media-result.schema.json)

## 选择组件

| 需求 | 安装的可选依赖 | 创建文件库时的设置 |
|---|---|---|
| 纯文本、CSV、网页、字幕、关键词和线索 | 基础包 | `vision=None` 或 `--vision none` |
| 文档解析、按颜色或参考图搜图、视频抽帧 | `files` | 默认 `vision="pixels"` |
| 用图找文字，或用中文查照片、视频、扫描页 | `files,vision` | `vision=VisionEncoder()` 或 `--vision clip` |
| 文档语义检索 | `semantic` | `encoder=Encoder()` 或 `--semantic` |
| 手机 HEIC / HEIF 照片 | `files,heif` | 导入与参考图检索时按后缀自动识别 |
| 截图、视频、图片和无文本 PDF 页的文字 | `ocr` | 导入时 `ocr=True` 或 `--ocr` |
| 音视频没有字幕时的本地转写 | `speech` | 导入时 `transcriber=WhisperTranscriber()` 或 `--speech base` |

可选依赖按需组合。Windows x64 CPython 3.12 可以下载[发布页](https://github.com/Genhutao/AI-memorybatter/releases/tag/v0.3.0)中的 wheel，安装时在文件名后加方括号，例如以下命令。

~~~powershell
python -m pip install ".\memorybatter-0.3.0-cp312-cp312-win_amd64.whl[files,vision,semantic,ocr,heif]"
~~~

源码用户在项目根目录执行以下命令。Windows 预编译 ZIP 已含动态库，可以跳过第一行。

~~~powershell
cargo build --release --locked
python -m pip install -r python/requirements-media.txt
$env:PYTHONPATH = "$PWD\python"
~~~

启用相应模型前先在本机准备文件。以下两个模块也可以从源码目录用 `python tools/prepare_vision.py` 和 `python tools/prepare_encoder.py` 调用。加 `--check` 只核查本地文件，不访问网络。

~~~powershell
python -m memorybatter.prepare_vision
python -m memorybatter.prepare_encoder
python -m memorybatter.prepare_vision --check
python -m memorybatter.prepare_encoder --check
~~~

图文编码使用 [Chinese CLIP 的量化 ONNX](https://huggingface.co/Xenova/chinese-clip-vit-base-patch16/tree/f26904860903e70e050b8f48255e5f48401816e9/onnx)。固定权重约 191 MB。下载工具核对字节数和 SHA-256，优先在本机拆出两个经校验的子图，使文字查询可独立运行。保留原模型和两个子图合计约 382 MB。`--no-split` 可跳过拆分，缺少已验证子图时可回退到完整模型。文档编码使用[中文 BGE](semantic.md)。RapidOCR 的运行包自带识别模型。

安装版默认在当前工作目录的 `.models/chinese-clip-vit-base-patch16` 和 `.models/bge-small-zh-v1.5` 下读取模型，源码版默认使用仓库根目录的 `.models`。跨目录使用时，先设置 `MEMORYBATTER_VISION_DIR`、`MEMORYBATTER_MODEL_DIR`，各自指向相应模型的文件夹，下载和检索保持一致。推理只读本地文件。

## 建立文件库

以下示例用 PowerShell。可以先用一个小文件夹试跑。根目录、单文件都支持。递归扫描会跳过隐藏项、符号链接、文件库目录和不支持的扩展名。

~~~powershell
python -m memorybatter media formats
python -m memorybatter media --db .\assets.mbdb ingest .\素材 --semantic --vision clip --ocr --clue 青鸟 --tag 验收 --checkpoint
python -m memorybatter media --db .\assets.mbdb search "蓝色界面的产品截图" --require-clue 青鸟 --limit 6 --html .\检索结果.html
python -m memorybatter media --db .\assets.mbdb search --image .\参考.jpg --channel text --limit 5
python -m memorybatter media --db .\assets.mbdb search --image .\参考.jpg --channel visual --kind video --start-ms 5000 --until-ms 30000
python -m memorybatter media --db .\assets.mbdb search --contains LT-2748 --group
python -m memorybatter media --db .\assets.mbdb stats
~~~

模块命令也可写为 `python -m memorybatter.media`。安装 wheel 后有 `memorybatter-media` 入口。查询与导入返回 UTF-8 JSON，成功时读取 `result`。目录中个别文件失败时返回退出码 2，标准错误里包含 `result.indexed`、`result.unchanged`、`result.failed` 和最多 100 条错误明细，已导入的文件会保留。单个操作失败使用退出码 1。

新库默认使用像素特征。首次导入时确定视觉和文档编码方式。后续 CLI 会读取已保存的模型标识，重新导入时按需重复传入 `--ocr` 和 `--speech`。更换模型需要用新目录从原件重新建库。已有的 `MemoryDB` 和 `Archive` 无需迁移。每次启动新进程需要打开索引并准备模型，高频查询请在 Python 应用内复用实例。

v0.3.0 起，使用 `--vision clip` 新建的文件库会额外生成图文索引。只想保留画面和原文索引时可在首次导入加 `--no-cross-modal`。旧版 CLIP 库不会自动升级。关闭后备份整个目录，再用 `python -m memorybatter media --db .\assets.mbdb upgrade` 从已存正文补建。升级后旧客户端无法打开。像素库或未启用视觉的库需从原件另建 CLIP 库。详见[迁移说明和演示](cross-modal.md)。

像素特征和以图搜文使用的 CLIP 正文向量默认用 SQ4 压缩筛选与浮点复排。中文 CLIP 画面向量和 BGE 文档向量默认使用 HNSW。可在 Python 构造函数指定 `graph="sq4"`、`"hnsw"` 或 `"flat"` 统一配置各路，也可在 CLI 子命令前添加 `--graph sq4`。同一库后续命令应继续使用相同参数。切换索引会从日志重新构建，切换后可执行 `checkpoint`。SQ4 在没有 AVX2 的机器上回退至浮点精确扫描。原始浮点向量始终保留。详见[向量策略](vector.md)和[10 万页对照实测](media-performance.md)。

### Python

~~~python
from memorybatter import Encoder, MediaDB, VisionEncoder

with MediaDB("assets.mbdb", encoder=Encoder(), vision=VisionEncoder(), ocr=True) as db:
    report = db.index_directory("素材", clues=["青鸟"], tags=["验收"])
    print(report["indexed"], report["failed"], report["errors"])
    db.checkpoint()
    answer = db.search(
        "正在发射的火箭", kind="video", channel="visual",
        start_ms=1000, until_ms=90000, filter={"all_clues": ["青鸟"]},
        group_by_source=True, limit=5,
    )
    for hit in answer["hits"]:
        print(hit["source"]["path"], hit["location"], hit["score"])
        print(hit["evidence"])
    print(answer["stats"])
    db.write_html(answer, "画面检索.html", title="正在发射的火箭")
~~~

有参考图时用 `db.search(image="参考图.png")`。支持本地图片路径和 Pillow 图像对象。若同时提供文字描述，先分别归一化图像和文字向量，按 70% 和 30% 组合。新建的 CLIP 库默认同时检索画面和文字。加 `channel="text"` 只取正文匹配，加 `channel="visual"` 只取相似画面。希望画面中必须包含某段文字时，需在导入时启用 OCR，检索时加 `filter={"contains": ["LT-2748"]}`。以图搜图需要按记录返回结果的场合可设置 `group_by_source=False`，同一文件允许出现多个帧或页面。

已经准备好参考图向量时，可重复使用 `v = db.image_vector("参考图.png")` 和 `db.search(visual_vector=v)`。仅限相同视觉编码空间，不能传普通文本向量或另一个视觉编码器的向量。通过 `db.preview(hit)` 可读取当前命中的 Pillow 缩略图，没有图像位置的文字命中返回 `None`。原件变更后先重新导入。HTML 报告使用嵌入缩略图和本机文件链接，支持视频起点和 PDF 页码片段标记，实际跳转取决于系统查看器。一次最多导出 100 条，目标文件必须尚不存在。默认不附查询图。显式传入 `reference=图片路径` 或 `--html 新报告.html --show-reference` 才会嵌入参考图缩略图。

### 批量以图检索

参考图已经编码时，`db.search_vectors(vectors, limit=5)` 一次查询多张图，按输入顺序返回多个标准结果。支持相同的文件、时间、标签和线索条件。支持 `channel`、`group_by_source`、`pool` 和 `calibrate_cross`。CLIP 库可批量搜文或融合画面和文字。涉及共同线索、标签和邻近事件的额外关联用单次 `db.search`。

~~~python
from memorybatter import MediaDB

with MediaDB("photos.mbdb") as db:
    db.index_directory("相册")
    vectors = [db.image_vector(path) for path in ["参考甲.png", "参考乙.png"]]
    answers = db.search_vectors(vectors, limit=5)
    for answer in answers:
        print([h["source"]["name"] for h in answer["hits"]])
~~~

每组最多 16 个向量，返回的 `stats.batch_size` 是实际分组大小。`stats.elapsed_us` 为该组墙钟耗时除以查询数，测量时不包含调用者生成输入向量的时间。符合条件的纯向量 SQ4 查询使用 `vector_sq4_batch`，将同一块压缩数据供一组查询复用。批处理中 `engine_us` 包含均摊的共享筛选时间。单个外部请求等待的是整批耗时。

### 重复查询缓存

需要反复打开相同检索结果时，可在常驻进程里显式设置 `MediaDB("photos.mbdb", cache_bytes=16 << 20)`。默认不开启。单次查询最多返回 100 条时可以使用此缓存。键包含实际编码后的查询向量、文本、过滤、分页与排序参数。参考图路径相同但图片内容变化时会重新编码并按新向量查找。`search_vectors` 始终运行批量检索。

缓存以最近使用顺序淘汰，最多 4,096 条。容量统计的是键和序列化结果字节，Python 容器自身还有额外开销。返回值是独立的，修改结果不会改变下一次命中。重新写入、删除、整理或关闭库会清空结果缓存。可以调用 `db.clear_result_cache()` 主动清空，`db.stats()["result_cache"]` 查看使用量。模型编码缓存独立维护。

启用后检查 `stats.cache_hit`。命中时仍会准备输入向量和构造返回对象，`engine_us` 为 0。需要测试真实索引性能时保持 `cache_bytes=0`。

## 格式、内容和位置

| 类别 `kind` | 输入及提取行为 | `location` 中的地址 |
|---|---|---|
| `image` | JPEG、PNG、BMP、WebP、GIF、TIFF、ICO、AVIF、HEIC、HEIF、APNG、JP2、TGA 等，受本机编解码器支持情况限制 | `width`、`height`，多页 `page`，动图 `frame` 和 `start_ms` |
| `video` | MP4、MOV、MKV、WebM、AVI 等，用 PyAV 解码第一路视频，按时间间隔和镜头变化抽帧 | 解码次序 `frame`、实际呈现时间 `start_ms`、是否因切镜抽取 `scene_cut` |
| `audio` | WAV、MP3、M4A、AAC、OGG、FLAC 等的字幕或语音转写 | `cue`、`start_ms`、`end_ms` |
| `subtitle` | SRT、WebVTT，可单独导入，也可与同名音视频配对 | 字幕序号和原始时间范围 |
| `pdf` | pypdf 读取页内文字，PDFium 复核部分异常编码并渲染画面，无字或文字层明显损坏的页面可选 OCR | `page` |
| `ebook` | EPUB 按书内阅读顺序提取章节与本地位图，不跟随网页外链 | `chapter` 为阅读顺序编号，`chapter_file` 为章节路径，插图另有 `member` |
| `document` | DOCX、ODT 正文段落，常见内嵌位图 | `paragraph` 或压缩包内 `member` |
| `slides` | PPTX 按演示顺序，ODP 按页，提取文字和常见内嵌位图 | `slide` 或 `member` |
| `table` | CSV、TSV、XLSX、ODS 按行读取，公式读取现有缓存或公式文本，不执行公式 | `sheet`、`row`，CSV 行号按逻辑记录计数 |
| `text`、`html` | TXT、Markdown、日志、代码、JSON、JSONL、HTML 等。HTML 忽略脚本和样式，不抓取外链 | 行号或提取文本中的字符范围 |

导入 PDF 时，如果正文含异常控制字符、替换字符，或缺少 Unicode 映射而使用特定东亚字体编码，会尝试由 PDFium 重新读取。若正文仍有明显乱码或缺失，并配置了 `--ocr`，会尝试从页面图像识别文字。少量缺字可能保留，复杂排版也可能改变阅读顺序。旧库的 `upgrade` 只处理库内既有文本。要修复已保存的乱码，请从原件重新导入，保留原有来源 ID、时间和标注。新版本第一次重新导入旧版 PDF 时会重新解析内容。

完整扩展名列表由 `MediaDB.formats()` 返回。按格式提取内容，不能将加密文件、压缩包、旧二进制 DOC/XLS/PPT 或不支持的编解码器当成已成功解析的素材。Office 文档中的图表、矢量形状、批注和版式不会完整渲染。需要保留最终页面外观时建议另存为 PDF。纯文本依次尝试带 BOM 的 UTF-16、UTF-8 和 GB18030，可用 `encoding` 或 `--encoding` 指定。

源码或解压包需要手机照片支持时，执行 `python -m pip install "pillow-heif>=0.22,<2"`。HEIF 多图容器按页编号。EPUB 支持无加密的 UTF-8 和带 BOM 的 UTF-16 章节。第几章按 EPUB spine 中的条目计数，可能包含封面、目录和前言。可以用 `filter={"ranges":{"mb.chapter":{"gte":2,"lt":5}}}` 查询第 2 至 4 个条目。

媒体帧从 0 开始，页码、章节、幻灯片、段落和行号从 1 开始。每个片段有从 0 开始的 `part`。`origin` 区分正文、图片、内嵌画面、OCR、字幕和语音转写等来源。单个长段默认拆成最多 640 字符的片段，相邻重叠 48 字符。`char_start` 和 `char_end` 是在所属段落、页面或文本内的左闭右开字符位置。视觉向量仅附在该页或画面的首片段。

视频默认约每 2 秒抽取一帧，并用相邻小图的平均 RGB 变化补充镜头切换。`every_ms` 与 `--every-ms` 调整间隔，`scene_threshold` 默认 0.24，设为 `None` 或使用 `--no-scenes` 可以关闭切镜检测。抽帧可能漏掉短暂画面或微小改动。单文件默认最多提取 4,096 帧，可用 `max_frames` 调整，超限会报告失败并保留原版本。扫描 PDF 和视频的 OCR 与模型推理会增加导入时间。

### 同时按画面和对白搜索

导入时添加 `align_captions=True` 或 `--align-captions`，会把覆盖当前抽帧时刻的字幕或语音转写附加到该帧。匹配规则为 `开始时间 ≤ 画面时间 < 结束时间`，同一时刻多条字幕会按开始时间合并。开启 OCR 后还会保留画面文字。即使某句台词很短，没有覆盖任何抽帧，仍然可以按独立的字幕片段搜索。

~~~powershell
python -m memorybatter media --db .\clips.mbdb ingest .\视频 --ext mp4 --align-captions --every-ms 500 --checkpoint
python -m memorybatter media --db .\clips.mbdb search --image .\参考.jpg --channel visual --contains XZ-97 --kind video --html .\定位.html
~~~

目录扫描时，同名字幕可作为视频附属文件，即使只选择了 `--ext mp4`。导入单个视频时用 `--subtitles` 指定字幕。带对白的帧可通过 `location.caption_origin` 和 `location.caption_count` 区分字幕、转写及重叠条数。可用 `filter={"attrs":{"mb.type":"frame"}}` 仅返回帧，或指定 `cue` 仅返回独立字幕。长文本切片时，视觉向量只与首片段关联，建议按需提高 `chunk_size`。

视频本身包含文本字幕时，可显式选择 `subtitle_track=0` 或 `--subtitle-track 0`。编号是字幕轨道内部从 0 开始的序号，和视频、音频轨道编号无关。此选项用于单个视频，可配合 `--align-captions`，与外部字幕互斥。支持解码器能读取且含有效起止时间的 SubRip、ASS、SSA、WebVTT、MOV Text 等文本字幕。无可用字幕、轨号无效或选择位图字幕会报告失败，原有索引保持不变。

~~~powershell
python -m memorybatter media --db .\clips.mbdb ingest .\会议.mkv --subtitle-track 0 --align-captions
python -m memorybatter media --db .\clips.mbdb search "绿色" --channel visual --contains PX-80
~~~

### 语音

有同名字幕时，目录导入优先使用 SRT，其次是 VTT。单文件可通过 `subtitles=` 或 `--subtitles` 指定。已有字幕时不重复调用语音识别。不带字幕的录音需要语音模型或自定义转写器。

~~~powershell
python -m pip install ".\memorybatter-0.3.0-cp312-cp312-win_amd64.whl[speech]"
python -m memorybatter.prepare_speech --model base
python -m memorybatter.prepare_speech --model base --check
python -m memorybatter media --db .\assets.mbdb ingest .\会议.wav --speech base --language zh
python -m memorybatter media --db .\assets.mbdb search "项目计划" --kind audio
~~~

使用本地 Whisper 的多语种 `base` 或 `tiny` 权重。默认在 `~/.cache/whisper` 查找，也支持 `XDG_CACHE_HOME` 和优先级更高的 `MEMORYBATTER_SPEECH_DIR`。源码模式可安装 `openai-whisper`、`torch>=2.6`、`av`。语音识别默认用 CPU，中文语言代码为 `zh`，自动检测为 `--language auto`。能搜索说话内容和片段时间，不提供说话人身份识别、音乐指纹或音效相似度。自动转写可能有同音字、漏字和时间偏差，关键记录请核对原录音。

~~~python
from memorybatter import MediaDB, WhisperTranscriber

with MediaDB("speech.mbdb", vision=None, transcriber=WhisperTranscriber("base")) as db:
    db.index_file("会议.wav", source_id="weekly-03")
    print(db.search("项目计划", source_id="weekly-03"))
~~~

自定义转写器提供稳定的 `model_id` 和 `transcribe(path)`，迭代返回带 `text`、`start_ms`、`end_ms` 的字典即可。

## 查询、过滤与排序

- `channel="auto"` 有文字查询时检索正文和可用画面，有参考图时检索画面和已启用的图文索引。`channel="visual"` 只查画面。`channel="text"` 在文字查询时查文件名和正文，在图片查询时等同于 `channel="cross"`，使用 CLIP 搜索正文、字幕、转写或 OCR。只传过滤条件时按事件时间从新到旧返回。
- `kind`、`extension` 和 `source_id` 都是硬过滤。`timestamp` 默认为文件最后修改时间，导入时可改成真实事件的 Unix 秒。`filter.from`、`filter.until` 和 `near` 使用这一时间轴。`start_ms` 和 `until_ms` 单独筛选画面或字幕的开始位置，两者采用左闭右开区间。
- `attrs` 可写入应用自己的字符串字段，`mb.` 前缀保留给内部属性。`filter={"ranges":{"mb.page":{"gte":3,"lt":9}}}` 选取第 3 至 8 页。同样可约束 `mb.bytes`、`mb.width`、`mb.height`、`mb.slide`、`mb.row`、`mb.start_ms` 等字段。没有相应字段的记录不会通过区间过滤。`filter.contains` 检查文件名和该片段的内容，以图搜文时只检查文件名和当前命中窗口。
- 文本向量和视觉向量独立建索引。像素模式保存 8 × 8 RGB 布局与 15 桶颜色特征，适合相似构图、色彩和简易查重。中文 CLIP 模式将 512 维模型特征和 15 桶颜色组合成 527 维视觉向量。颜色描述仅作为软证据。视觉通道的 `semantic` 是对组合特征的余弦打分。以图搜文单独使用 512 维图文向量，不附加颜色。
- 单通道保留原生得分。双通道在各自的候选中，根据余弦值、字面短语、编号、原生排序与名次调整分值。两路命中同一片段时，取两路中较高的分数，再加 `0.35 × 较低分 × (1 - 较高分)`。融合参数是经验值，得分不表示概率。可从 `evidence.text`、`evidence.visual` 或 `evidence.cross` 读取各自的 `rank`、原生 `score`、调整后 `strength` 及 `features`。
- 默认双通道每路取 `max(24, 3 × (limit + offset))` 条，最多 10,000 条。`pool` 可显式给定候选量。`group_by_source=True` 每个来源保留最高分片段，候选不足时默认扩大范围。[单个大文件占满以图搜文结果时](cross-modal.md#一份文件占满结果时)，引擎还可以排除该文件再补查其他来源。`mode="exact"` 控制单路精排，跨路合并仍受候选上限约束。`stats.exhaustive` 会在可能截断融合或分组结果时标为假。
- `stats.encode_us` 是准备查询向量的耗时。`engine_us` 为各次 Rust 检索累计耗时。`elapsed_us` 包括编码、检索、融合、来源定位和 Python 返回对象构造，不包括启动进程、打开库或导出 HTML。更多原生字段见[通用查询规则](query.md)。

## 增量写入与恢复

不依赖外部文件的记忆可用 `db.index_note(text, source_id="...")` 或 `db.index_notes(records)` 写入。`kind="note"` 只查这类记录，`read_note(id)` 用于读取全文。笔记没有外部路径，`source.path` 为 `null`。同一批笔记在一次事务内切换版本。第一次写入笔记会启用旧客户端不认识的新目录特性，详见[笔记与升级指南](cross-modal.md)。

每个文件默认使用规范化绝对路径派生的稳定 ID，也可以提供 `source_id`。重新导入会检查原文件和字幕的 SHA-256、索引选项、线索和属性。未变化时直接返回 `unchanged=True`。模型或自定义程序的处理方式变化时可使用 `force=True`。路径变化会产生新 ID，建议移动文件前分配业务 ID。`index_directory` 不会删除已不在原目录里的旧数据。

每个文件独立发布。正文、画面和图文索引各用独立的原生追加日志。SQLite 先记录待回收的新版本，再分批写入所有已启用的索引。全部成功后一次事务切换文件指向并标记旧版本待回收。进程意外退出时，重开会清除没有发布的片段或已过期的旧片段。更新后片段 ID 会变化，业务侧长期保存 `source.id`。同一实例的操作串行，批量导入大型文件时请预留等待时间。

- `db.sources()` 分页查看所有来源，`db.source(id)` 读取单个清单。`db.delete(id)` 对文件只移除索引，对库内笔记会删除这条笔记。
- `db.checkpoint()` 生成加速快照。大量更新后使用 `db.compact()` 整理旧版本，需要额外内存和磁盘空间。目录内的索引需能装入可用内存。
- 文件库目录包含 `media.sqlite3`、`text.mbdb`、启用视觉时的 `visual.mbdb` 以及启用以图搜文时的 `cross.mbdb`。请关闭后整体备份，原文件另行保留。数据库、文本和预览没有加密，限可信目录和可信输入使用。
- 解析限制包括单图 4,000 万像素、文本文件 64 MiB、PDF、EPUB 和 Office 文件 256 MiB、EPUB 和 Office 展开后每本或每份合计 256 MiB、PDF 4,096 页、每文件 10 万片段。限制旨在控制资源使用，解析器不能充当处理不可信上传文件的隔离环境。
