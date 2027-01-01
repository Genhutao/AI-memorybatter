# 多格式检索实测

[使用指南](media.md) · [v0.3.0 以图搜文与关联检索实测](cross-modal.md) · [向量索引](vector.md) · [普通记忆库与分片容量](performance.md)

v0.2.0 在 Windows x64、Intel Core i5-12400F、32 GiB 内存上运行。使用 Rust 1.100.1 的 release 构建、Python 3.12.10、Pillow 13.0.0、PyAV 17.0.0、ONNX Runtime 1.26.0，模型在 CPU 上推理。机器还在运行其他工作，独立复核期间系统总 CPU 使用率为 99.9% 至 100%。原始数据保留了 P50、P95、P99 和样本量。

**怎么选**　按中文描述找画面用 Chinese CLIP，按文字查扫描件或字幕用 OCR 或时间轴字幕。用已知截图找相似画面时，像素模式可直接使用。知道文件或时间范围时优先加硬过滤。大量参考图先编码再批量查。单条无过滤查询、批量均摊耗时和重复请求缓存分别计时。

## 中文描述与参考图

在 scikit-image 0.26.0 自带的 16 张图片上，去掉有语义的文件名，使用 527 维视觉索引。每张图片预先给定两条中文描述。参考图取中心约 90% 的宽高，缩小到最长边 176 像素，再经过质量 65 的 JPEG 压缩。检索只使用画面向量，未提供 OCR、字幕或其他文本线索。

| 任务 | 首位命中 | 前三命中 | 前五命中 |
|---|---:|---:|---:|
| 中文描述找图片 | 32/32 | 32/32 | 32/32 |
| 变换后的参考图找原图 | 16/16 | 16/16 | 16/16 |
| 中文描述定位 MP4 文件和时间 | 30/32 | 31/32 | 32/32 |
| 参考图定位 MP4 文件和时间 | 16/16 | 16/16 | 16/16 |

视频由上述样本在本机编码为四段 MPEG-4 视频，每段四个一秒钟场景，320 × 320、每秒 4 帧。每秒抽一帧，关闭切镜补帧。**文件和该场景的开始毫秒同时匹配**才算命中。中文查询中“钟表上的指针”排第 4，“月球表面”排第 2。这里测的是受控样例，不能据此推断真实长视频、快速运动、短镜头或大型开放图库的正确率。

| 16 张图，返回 5 条 | Rust P50 | Python P50 | Python P95 |
|---|---:|---:|---:|
| 新中文描述，包含本机推理 | 54.0 µs | 19.14 ms | 29.81 ms |
| 已缓存文本向量，仍执行索引检索 | 20.9 µs | 253.2 µs | 336.4 µs |
| 已准备好的参考图向量 | 19.7 µs | 206.5 µs | 342.4 µs |

模型已初始化。新描述在清空编码缓存后各测一次，另外两项运行 20 轮。此处未启用查询结果缓存。首次安装、打开模型、读取参考图片、文件入库和制作预览另计。[完整记录与逐题排名](measurements/media-vision.json) · [评测代码](../tools/evaluate_media.py)

## 10 万页视觉向量

生成 200 个多页 TIFF，每个 500 页。每页由随机 8 × 8 RGB 网格放大至 32 × 32，使用真实文件解析、207 维布局与颜色特征、双索引和 SQLite 目录。查询页经过双线性重采样至 48 × 48 和质量 75 的 JPEG 压缩。下表只测已经算好参考图向量的热查询，数据库在计时前关闭并从快照重开。

最先用 128 个样本检查方案。在[第一次测试](measurements/media-100k-initial.json)中，默认 HNSW 能将原图排到第一，但只找回精确排序前五名中的 71.72%。因此加入 SQ4 先筛选再复排。最后用种子 720399 抽取**另 256 页**复核，与前 128 页无交集。两套索引从同一份入库数据派生，查询顺序和原始浮点向量相同。

- 文件页首命中率看第一名是否是查询图对应的源文件和页码。Recall@5 是前五名 ID 与同一特征空间浮点全量扫描的交集占比。两者都不能代替自然语言相关性评测。
- 不使用结果缓存，每组 256 条请求执行 5 轮，单条测试每项 1,280 次。Rust 计时覆盖核心检索。Python 计时还包含参数传递、来源关联、证据和返回对象构造。
- 以下耗时单位为微秒。分组一行是每批 16 条的总耗时除以 16，再对 80 批取百分位。单个调用需要等整批返回。

| 检索策略 | 文件页首命中率 | Recall@5 | Rust P50 | Python P50 | Python P95 |
|---|---:|---:|---:|---:|---:|
| HNSW 默认宽度 96 | 99.22% | 69.61% | 539.5 | 874.8 | 3,572.1 |
| HNSW 宽度 384 | 100% | 88.05% | 1,961.8 | 2,432.0 | 7,550.6 |
| HNSW 宽度 1,536 | 100% | 98.44% | 5,889.0 | 6,369.9 | 13,905.4 |
| SQ4 默认复排 96 条 | 100% | 100% | 1,175.1 | 1,591.4 | 3,480.7 |
| SQ4 每批 16 条，单条均摊 | 100% | 100% | 460.6 | 641.6 | 750.8 |
| 指定文件和页码区间后精排 | 100% | 100% | 88.2 | 299.5 | 518.5 |
| 全量浮点扫描 | 100% | 100% | 8,373.4 | 8,821.7 | 16,379.5 |

页码过滤取目标页前后各最多 60 页，单个文件最多 121 页参与精排，已知位置使任务更容易。SQ4 在这组样本上找回全部五个相邻结果，其他数据集可能存在量化遗漏。追求完整单通道排序可以指定 `mode="exact"`。HNSW 的无过滤单次查询中位数较低，应用可以显式指定 `graph="hnsw"`。

另外打开一个实例并设置 16 MiB 结果缓存。预热同一组 256 个请求后，1,280 次重复查询全部命中缓存，并逐条核对返回内容。键和序列化结果占用 1.17 MiB，Python 端 P50 为 108.7 µs，P95 为 497.0 µs。此时跳过了检索引擎，未计入上表。

[HNSW 复核数据](measurements/media-100k-hnsw.json) · [SQ4 复核及缓存数据](measurements/media-100k-sq4.json) · [压测代码](../tools/bench_media.py)

### 建库和容量

[独立从头构建 SQ4 的记录](measurements/media-100k-build-sq4.json)包括 TIFF 生成、逐页解码、特征生成、写入和快照，合计 1,594.7 秒。数据库文件总计 310.19 MiB，输入 TIFF 另计，进程峰值工作集 216.62 MiB，重开耗时 1.512 秒。构建时使用每批 128 页，后续已将待清理片段范围的 SQLite 写入改为每 1,024 行预留一次。这次记录保留了优化前的写入耗时。复核文件中 `reused_corpus=true` 时，`build_and_checkpoint_seconds` 继承最初建库配置，不能用于比较两种策略的构建速度。

这是实际验证过的规模。`MediaDB` 需要让索引装入可用内存。图像尺寸、OCR 文本长度、字幕、抽帧数和向量维度都会改变容量。单张图片、文档中的每页以及视频中的每个抽帧都可能形成独立片段。长篇正文还会分块。普通记忆库的百万级与分片测试见[核心检索实测](performance.md)。

## 复现

源码环境先按[安装步骤](media.md)准备依赖和本机图文模型。下列命令会在 `.bench` 下创建新的测试库，请为未压缩 TIFF、索引及复制件留出足够空间。模型和样本文件均无需提交。

~~~powershell
python -m pip install "scikit-image==0.26.0" psutil
python tools/evaluate_media.py --rounds 20 --video --output .bench/vision.json
python tools/bench_media.py --keep .bench/grid-hnsw --graph hnsw --queries 128 --rounds 3 --compare
Copy-Item -LiteralPath .bench/grid-hnsw -Destination .bench/grid-sq4 -Recurse
python tools/bench_media.py --reuse .bench/grid-sq4 --graph sq4 --queries 256 --query-seed 720399 --rounds 5 --compare --cache-mib 16 --output .bench/sq4-check.json
python tools/bench_media.py --reuse .bench/grid-hnsw --graph hnsw --queries 256 --query-seed 720399 --rounds 5 --compare --output .bench/hnsw-check.json
~~~

直接建 SQ4 库可用 `python tools/bench_media.py --graph sq4 --keep .bench/direct --compare`。仅检查流程时可用 `--files 4 --pages 20 --queries 8 --rounds 1`。小库会自动精排。

已有语义和视觉模型时，使用 `python examples/media_demo.py .bench/demo` 在全新目录生成图片、带时间字幕的示例视频、两份本地 HTML 报告和结构化 JSON。运行全部可选格式测试还需要 `pytest`、`jsonschema`、`python-docx`、`python-pptx`、`openpyxl` 和 `pillow-heif`。
