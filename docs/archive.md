# 分片归档

`Archive` 适合按月、按项目或按来源封存的记忆。每个分片是一套完整的本地索引。目录记录分片的行数、时间上下界和文件大小，查询只打开需要的分片。热分片按最近使用时间保留，默认同时打开两个。推荐把经常共同查询的内容放入同一分片，尤其是需要通过链接扩展的记忆。

## 写入和查询

先构建 Rust 动态库，再从项目根目录运行 Python 代码。以下示例第一次运行时封存两批记录，后续可以重新打开同一目录查询。

```powershell
cargo build --release
$env:PYTHONPATH = "python"
```

```python
from memorybatter import Archive

with Archive("history.mbdb", dimension=2, max_open=2) as archive:
    existing = {row["name"] for row in archive.shards()}
    if "一月" not in existing:
        archive.add_shard("一月", [
            {"id": "1", "timestamp": 1704067200, "text": "仓库盘点",
             "clues": ["仓储"], "vector": [0.1, 0.9]},
        ])
    if "二月" not in existing:
        archive.add_shard("二月", [
            {"id": "1", "timestamp": 1706745600, "text": "到站接同事",
             "clues": ["出差"], "vector": [0.9, 0.1]},
        ])
    result = archive.search(
        "车站接人", vector=[1.0, 0.0], clues=["出差"],
        shards=["一月", "二月"],
        filter={"from": 1706745600, "until": 1709251200},
        near={"at": 1706745600, "half_life": 86400},
        limit=5,
    )
    print(result["hits"][0]["shard"], result["hits"][0]["id"])  # 二月 1
    print(result["stats"]["pruned_by_time"])  # 1
    print(archive.get("二月", "1"))
```

- 这里的二维向量仅用于展示 API。实际可传入 `Archive(path, encoder=Encoder())` 使用[本地中文模型](semantic.md)。也可由上游提供向量，初次创建时指定 `dimension`。不传二者时，新归档采用 0 维，仍支持词法、线索、时间和属性查询。重开已有归档可省略维度。所有分片应使用同一模型和相同的向量处理方式，目录只检查向量长度。
- `add_shard(name, records, batch_size=512)` 接受生成器，逐批调用原生写入接口。每个分片不能为空。分片名区分大小写，最长 128 个字符，可用中英文字母、数字、下划线、连字符和内部的单个点。名称不参与文件路径拼接。
- 分片内禁止重复 ID，包括跨批次重复。分片之间允许重名，完整标识为 `(shard, id)`。已发布分片不能再追加、改写或覆盖。需要修订的活跃数据可以先放在普通 `MemoryDB` 中，整理完再封存。
- `archive.shards()` 返回各分片元数据，`archive.stats()` 返回总行数、存储字节数和当前打开的分片。二者只读目录。`archive.get(shard, id)` 返回原始记录，找不到 ID 时返回 `None`，未知分片名会报错。

## 为历史数据节省空间

新归档默认采用 `graph="hnsw"`。如果大多数请求会通过时间、客户、项目等条件缩小到小分片中的少量记录，可以选用 `graph="flat"`，省去建图和邻接表。归档目录会保存该选择，重新打开时可省略参数。同一归档不混用两种索引。

~~~python
from memorybatter import Archive

def seal_month(records):
    with Archive("sensor-history.mbdb", dimension=32, graph="flat", max_open=2) as archive:
        info = archive.add_shard("2026-12", records, batch_size=1024, checkpoint=False)
        return info["live"], info["log_bytes"]
~~~

默认 `checkpoint=True` 会同时保存日志和索引快照。按分片设置 `checkpoint=False` 可以只保留日志，减少磁盘使用。下次冷打开会回放该片的日志重建索引。HNSW 重建可能耗时较长，建议为常用分片保留快照。两种存储策略都支持提前加载。请结合[容量与冷启动实测](performance.md)确定分片大小。

## 在请求到来前加载常用分片

首次打开分片需要读磁盘、校验日志和恢复索引。如果已知接下来要查哪些月份，可在服务启动或会话切换时调用 `preload`。保持同一个 `Archive` 实例供后续查询使用。

```python
from memorybatter import Archive

with Archive("history.mbdb", max_open=2) as archive:
    report = archive.preload(["一月", "二月"])
    print(report["elapsed_us"], report["evicted"], report["open_shards"])
    for name, item in report["shards"].items():
        print(name, item["source"], item["open_us"], item["snapshot_loaded"])
    result = archive.search("车站", shards="二月")
    print(result["stats"]["cache_hits"])  # 1
```

- 参数可以是单个分片名或名称序列，重复名称只计一次。空序列不加载分片。去重后超出 `max_open`、名称非法或分片不存在时，在改变缓存前报错。若读取文件时发生故障，已完成的加载或淘汰可能保留。
- `shards[name].source` 的 `snapshot` 表示本次通过快照加载，`wal` 表示从日志恢复，`cache` 表示直接复用驻留分片。`snapshot_loaded` 记录该句柄首次打开时是否采用快照。如此可以区分复用快照恢复的句柄和复用日志恢复的句柄。
- `open_us` 为逐片获取句柄时间之和，`elapsed_us` 还包含等待实例锁和核对目录的时间。`cache_hits` 与 `cold_opens` 分别为命中和新加载的分片数。`evicted` 列出被淘汰的旧分片，`open_shards` 列出当前驻留分片，最久未使用的在前。
- 预热不运行查询或编码模型，也不会锁定驻留状态。之后读取其他分片或构建新分片时仍可能发生淘汰。

## 按属性减少磁盘读取

按项目或地区拆分归档时，将这些条件写入每条记忆的 `attrs`。以下示例创建两个独立分片。第二次运行时请使用新的目录，以免重复封存同名分片。

```python
from memorybatter import Archive

with Archive("regions.mbdb", max_open=1) as archive:
    archive.add_shard("东区", [{"id": "01", "text": "巡检记录", "attrs": {"站点": "A"}}])
    archive.add_shard("西区", [{"id": "01", "text": "巡检记录", "attrs": {"站点": "B"}}])
    result = archive.search("巡检", filter={"attrs": {"站点": "B"}})
    print(result["hits"][0]["shard"])          # 西区
    print(result["stats"]["pruned_by_attrs"])  # 1
    print(result["stats"]["cold_opens"])       # 1
```

属性键和值都按原始字符串精确匹配，区分大小写和空格。多个条件必须在同一条记忆上成立。目录只记录分片里出现过的不同属性值。只要能证明某个必要条件在整个分片中从未出现，就跳过这个分片。不同属性可能分别出现在两条记录上，所以保留下来的分片仍会执行逐条硬过滤。

新封存的分片将属性摘要与目录行放在同一事务提交。摘要以明文存入 `archive.sqlite3` 的附加表。属性名超过 64 个或摘要编码后超过 16 KiB 时，这个分片不生成摘要。单个属性超过 64 种不同值，或不同值合计超过 4096 个 UTF-8 字节时，仅将该属性标为未知。查询未知属性会保留该分片，其他已知属性仍可能证明其不匹配。

旧目录首次打开时自动增加空的摘要表，已有分片无需重建。未生成摘要、缺失摘要或摘要校验失败时，仍由分片内索引检索。高基数字段（例如每条记录的唯一订单号）适合在片内过滤。若能同时提供低基数的项目名或时间范围，可进一步缩小检索范围。

## 用硬线索与标签跳过分片

新封存的分片会把线索和标签词典各自编码为布隆过滤器。写入与查询都由原生引擎完成 Unicode 规范化，再对规范化词项求 CRC32 指纹。每个词典的位图最多使用 16 KiB。超过 32,768 个不同值时省略该字段的摘要。摘要缺失、格式不匹配或校验失败时，查询保守地保留相应分片。

对 `all_clues` 和 `all_tags`，只要缺少一个必需值就可跳过。对 `any_clues` 和 `any_tags`，所有候选都缺失时才能跳过。`clue_groups` 和 `tag_groups` 逐组检查，只要有一组的全部候选都缺失就跳过该分片。指纹碰撞可能导致多读一片，最终结果由片内完整字符串核验。软线索和排除项不参与这一步。

## 如何路由和合并

1. 传 `shards="二月"` 或分片名列表限定检索范围。省略时查询全部，空列表返回空结果。名称去重后再计算。时间使用 Unix 秒，`filter.from` 包含起点，`filter.until` 不含终点。先排除时间区间不相交的分片，再检查 `filter.attrs`。使用正负样例 `feedback` 时必须用单个字符串指定分片，例如 `shards="二月"`。此时直接进入该分片校验样例 ID 和过滤条件，避免因目录裁剪而漏报不合法的样例。
2. 无过滤条件且只需最新记录时，目录索引按最大时间降序、分片名升序直接读取前 `offset + limit` 个分片。每个已发布的分片至少有一条最大时间记录，因此之后的分片无法进入该页。附带硬过滤或 `near.at` 时，以时间范围估计每片的最佳可能名次，再按需打开。此时并列时间边界仍会检查。加入内容信号或显式权重后不做这一步推断。
3. 有编码器且未提供向量时，非空文本只编码一次。没有候选分片时不触发编码。每片独立取前 `offset + limit` 条，合并后统一分页。该和最多为 10000。分片返回的同分结果按有效时间锚点距离、时间从新到旧、分片名升序、片内原顺序排列。
4. 编号的识别及覆盖率分母由查询本身决定。词法 BM25 统计、线索频率、链接和候选扩展都取自各分片内部。不同分片的分数会直接比较。即使用 `mode="exact"`，合并排序也可能与将所有记录放进同一大库的排序不同。跨片重名 ID 不去重，跨片图关系不会自动传播。
5. 必须匹配特定编号时，建议将编号存入属性，查询时使用 `filter={"attrs": {"编号": "AC-123"}}`。如只要求在正文出现一段连续原文，可用 `filter={"contains": ["AC-123"]}`，它也会匹配更长的编号。

每条结果有 `shard` 字段。路由和计时信息在 `result["stats"]` 中。

| 字段 | 含义 |
| --- | --- |
| `shards_total`、`shards_searched` | 归档分片总数和真正执行检索的分片数 |
| `pruned_by_name`、`pruned_by_time`、`pruned_by_attrs`、`pruned_by_rank` | 分别因名称、时间区间、精确属性和时间排序上界排除的分片数 |
| `attrs_fallback` | 因属性摘要缺失或不完整而保留的候选分片数。之后仍可被时间排序上界排除 |
| `pruned_by_labels`、`labels_fallback` | 线索与标签摘要排除的分片数，以及因摘要不可用而保留的分片数 |
| `route_cached` | 复用相同名称、时间段、属性、硬线索与标签、最新记录页长所对应的路由。每次仍会执行检索并检查其余条件 |
| `cold_opens`、`cache_hits` | 本次新装入的分片数和已在进程内打开的分片数 |
| `encode_us`、`open_us`、`engine_us` | 单次查询向量编码、分片获取与加载、各片原生检索的耗时总和，单位微秒 |
| `elapsed_us` | Python 归档查询总耗时，包含等待实例锁、路由、原生调用和合并 |
| `shards`、`exhaustive` | 各分片执行统计（含 `snapshot_loaded`），以及参与查询的分片是否都采用完整候选检索 |

## 容量和故障边界

内存中同时保留的原生分片数由 `max_open` 控制，构建中的分片占一个名额。单个分片的完整索引仍须能装入内存，批量大小只限制一次送入的记录数。目录最多缓存 64 个小范围路由，每个缓存不超过 32 个分片。跨片查询还需要候选分片列表、逐片统计和当前结果页的内存。无时间范围的内容查询可能逐片读取整个归档，冷加载延迟会累加。

使用专用、可信的本地目录和单个写入者。一个实例可跨线程共享，操作按实例串行，防止正在查询的句柄被淘汰。不同进程或实例同时打开同一原生分片会触发独占锁错误。请使用 `with` 或显式 `close()`。导入用的生成器和编码器不应回调同一个归档。

新分片写入随机命名的 `part-...` 私有目录。所有批次成功、行数验证通过、按选项生成快照并关闭数据库后，才通过 SQLite 事务写入 `archive.sqlite3` 目录。导入中断前已封存的记录仍可查询。异常退出或提交状态不明时，磁盘上可能留下未登记的私有目录。读取时不会自动发布它们，也不会递归清理目录。备份时先关闭归档，完整复制目录文件与所有分片。缺失或长度异常的已登记日志会触发错误，避免静默创建空库。

## 复现实测

以下命令在系统临时目录创建独立测试库，完成后自动清理。第二条使用固定种子的随机向量，只衡量容量和速度。语义质量请看独立标注语料。

```powershell
python examples/archive_demo.py --shards 8 --rows 4096 --rounds 500 --max-open 2
python examples/archive_demo.py --shards 4 --rows 1024 --dimension 512 --rounds 500 --max-open 2
python -m pytest -q python/tests/test_archive.py
```

在 Windows、i5-12400F、Python 3.12 和 release 动态库上，临时目录位于 I 盘。查询组合了中文关键词、时间窗口和一条硬线索，返回前 5 条，不返回正文与评分明细。每轮过滤到一个分片，线索组随查询轮换。512 维查询向量在计时前生成。热查询各测 500 次，冷查询每片各测一次。冷指尚未打开分片，操作系统文件缓存可能已经预热。

| 指标 | 8 × 4096 条，无向量 | 4 × 1024 条，512 维 |
| --- | ---: | ---: |
| 日志合计 | 6,214,416 B | 9,194,920 B |
| 快照合计 | 16,669,656 B | 11,003,052 B |
| 进程峰值工作集 | 31.67 MiB | 59.21 MiB |
| 首次加载并查询 P50 | 13.07 ms | 397.29 ms |
| 热查询 Python 端到端 P50 / P95 / P99 | 119.0 / 497.3 / 4123.3 µs | 324.5 / 3497.8 / 24163.0 µs |
| 热查询原生检索 P50 / P95 / P99 | 22.2 / 57.0 / 142.1 µs | 39.4 / 107.0 / 622.8 µs |
| 获取最新一条实际访问分片 | 1 / 8 | 1 / 4 |

工作集通过 Windows 进程的 `peak_wset` 额外采样。两组分片大小和记录总数不同，测试期间另有任务竞争机器资源。以上数值适合复现实验条件，不能据此承诺不同负载下的延迟上限或最大记录数。
