# 离线中文语义检索

用同一个模型把记忆正文和查询变成 512 维单位向量。记忆只在写入或修改时编码。查询可以提前编码，或者复用进程内的查询缓存。Rust 核心也可直接接收上游模型提供的向量。

## 安装和离线部署

在项目根目录执行以下命令。只需联网安装依赖和首次下载模型。

```powershell
python -m pip install -r python/requirements-encoder.txt
python tools/prepare_encoder.py
python tools/prepare_encoder.py --check
$env:PYTHONPATH = "python"
```

默认模型目录是项目下的 `.models/bge-small-zh-v1.5/`。下载器先在同一目录写临时文件，确认字节数和 SHA-256 后再替换目标。文件已经通过校验时跳过下载。`--check` 只核查本地文件。离线机器可复制整个模型目录，用环境变量 `MEMORYBATTER_MODEL_DIR` 指向包含下面两个文件的目录。也可向下载器传 `--dir`，向构造函数传 `model_dir=`。

安装 wheel 后可直接运行 `python -m memorybatter.prepare_encoder`，支持同样的 `--check` 与 `--dir` 参数。安装版默认查找当前工作目录下的 `.models/bge-small-zh-v1.5/`。建议在不同目录运行程序时设置固定的 `MEMORYBATTER_MODEL_DIR`。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| tokenizer.json | 439125 | `48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26` |
| model_quantized.onnx | 24010842 | `15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc` |

[原始模型 BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的模型卡标注 MIT 许可。项目使用 [Xenova 转换的 ONNX 权重和分词器](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)，固定版本 `75c43b069aac4d136ba6bc1122f995fedcfd2781`。转换仓库的模型卡没有另列许可。模型缓存在本机，不随源代码提交。

## 编码

```python
from memorybatter.encoder import Encoder

encoder = Encoder()
documents = encoder.encode(["换乘去机场的地铁要到二号航站楼下车。", "酒店早餐在二楼。"])
query = encoder.encode(["赶飞机该在哪一站下？"], query=True)[0]

scores = [sum(x * y for x, y in zip(row, query)) for row in documents]
print(encoder.dimension, scores)
encoder.clear_cache()
```

- 构造函数只读取并验证本地模型。推理在本机 CPU 上运行，查询和正文都不会发往远程服务。建议每个进程复用一个实例。
- 默认 `threads=1`、`batch_size=16`。正文不加提示词，查询按上游建议添加中文检索指令。可用 `query_instruction=""` 关闭指令。分词前小写化拉丁字符，产品名的大小写差异需要用独立字段限定。
- 每个窗口最多 512 个词元，包括首尾特殊词元和查询指令。取第一个词元的最后一层向量并做 L2 归一化。超过窗口时按顺序分块，按各块正文词元数加权合并后再次归一化。若一条长记忆横跨多个主题，分段入库有助于找回局部细节。
- 默认只缓存最近 256 个查询，最长 4096 个字符。命中后复制结果列表，调用方修改返回值不会污染缓存。敏感查询可设 `cache_size=0`，也可调用 `clear_cache()` 清除当前缓存。每个缓存项会保留查询原文及其向量。
- `encode([])` 返回空列表。空白文本、无效参数、模型缺失或文件不匹配会抛出明确异常。仅用时间或线索检索时可以跳过编码。
- 512 维仅表示长度。换底层模型或更改正文处理方式后必须重算已有向量。量化推理可能受同批其他文本、运行时版本或硬件影响，逐条与批量编码的排序可能有小幅变化。

## 可复现的离线评测

在项目根目录准备好模型和 `pytest` 后运行。

```powershell
$env:PYTHONPATH = "python"
python -m pytest -q -s python/tests/test_encoder.py
```

`data/semantic_memories.jsonl` 和 `data/semantic_queries.jsonl` 含 96 条原创中文记忆与 96 条释义查询。记忆按 24 组相近主题构造，组内包含相同人物、相反出行方向、不同时间和物件等干扰项。每个查询的 `relevant` 给出目标 ID。这里仅计算所有文档向量与查询向量的点积，不使用词法、线索、时间或近似向量索引。

另有 `data/semantic_holdout_memories.jsonl` 和 `data/semantic_holdout_queries.jsonl` 独立保留集，含不同主题的 64 条记忆和 48 条口语化查询。该测试仅检查其文件结构与样本隔离，调参时请使用前一组数据。固定参数后再在保留集上测泛化能力。

在 Windows、i5-12400F、Python 3.12.10、ONNX Runtime 1.26.0、tokenizers 0.23.3、NumPy 2.4.4 上的本地结果如下。文档和查询按文件顺序分批，每批 16 条。

| 模式 | 首位命中 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| 批量文档、批量查询 | 82/96 | 94/96 | 96/96 | 0.9196 |
| 批量文档、逐条查询 | 81/96 | 94/96 | 95/96 | 0.9123 |

MRR 为首个相关结果排名倒数的平均值。这批问题各标注一条目标记忆，所以 Recall@k 等于目标出现在前 k 位的比例。样本规模小、语料为人工构造，不能据此推断任意业务的准确率。典型误检包括买票的去程与回程、电脑丢失与电脑摔坏。对方向、状态或时间有硬要求时应同时提供相应结构化字段。

同一次本机试跑先预热模型，再依次逐条编码 96 个不同查询。未命中的 P50 为 8.69 ms、P95 为 20.84 ms。接着重复 10 轮相同查询，缓存命中的 P50 为 2.4 µs、P95 为 2.9 µs。以上仅为 Python `encode` 单次调用，包含生成返回列表，不含模型启动、Rust 检索、序列化和传输。本机测试期间同时有其他任务占用 CPU，实际延迟应在目标负载下另测。
