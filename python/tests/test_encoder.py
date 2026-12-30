"""Offline checks. Only the inference tests need a prepared model."""

import hashlib
from io import BytesIO
import json
from math import dist
from pathlib import Path
import subprocess
import sys

import pytest

from memorybatter.encoder import Encoder, FILES, model_directory
from memorybatter import prepare_encoder


ROOT = Path(__file__).resolve().parents[2]


def corpus(prefix="semantic"):
    def rows(name):
        lines = (ROOT / "data" / f"{prefix}_{name}.jsonl").read_text("utf-8").splitlines()
        return [json.loads(line) for line in lines]

    return rows("memories"), rows("queries")


@pytest.mark.parametrize("prefix", ["semantic", "semantic_holdout", "blind"])
def test_judgments_are_complete(prefix):
    memories, queries = corpus(prefix)
    ids = {m["id"] for m in memories}
    assert len(memories) == len(ids) >= 50
    assert len(queries) == len({q["text"] for q in queries}) >= 48
    assert all(q["relevant"] and set(q["relevant"]) <= ids for q in queries)
    assert not {m["text"] for m in memories} & {q["text"] for q in queries}


def test_holdout_is_distinct():
    a, b = corpus()
    c, d = corpus("semantic_holdout")
    e, f = corpus("blind")
    assert not {m["id"] for m in a} & {m["id"] for m in c}
    assert not {m["text"] for m in a + b} & {m["text"] for m in c + d}
    assert not {m["id"] for m in a + c} & {m["id"] for m in e}
    assert not {m["text"] for m in a + b + c + d} & {m["text"] for m in e + f}


@pytest.mark.parametrize("payload", [b"short", b"corrupt", b"too many", b"correct"])
def test_only_verified_model_files_replace_cache(tmp_path, monkeypatch, payload):
    target = tmp_path / "model.onnx"
    target.write_bytes(b"previous")
    monkeypatch.setattr(prepare_encoder, "urlopen", lambda req, timeout: BytesIO(payload))
    args = (target, "onnx/model.onnx", 7, hashlib.sha256(b"correct").hexdigest())
    if payload == b"correct":
        prepare_encoder.fetch(*args)
        assert target.read_bytes() == payload
    else:
        with pytest.raises(OSError):
            prepare_encoder.fetch(*args)
        assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_missing_model_and_offline_check_do_not_download(tmp_path, monkeypatch):
    directory = tmp_path / "no-model"
    monkeypatch.setenv("MEMORYBATTER_MODEL_DIR", str(directory))
    with pytest.raises(FileNotFoundError, match="memorybatter.prepare_encoder"):
        Encoder()
    result = subprocess.run(
        [sys.executable, ROOT / "tools" / "prepare_encoder.py", "--check"],
        capture_output=True,
    )
    assert result.returncode == 1
    assert result.stderr.count(b"Missing or invalid") == len(FILES)
    assert not directory.exists()


def test_corrupt_tokenizer_is_rejected_before_loading_runtime(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_bytes(bytes(FILES[0][1]))
    with pytest.raises(ValueError, match="integrity"):
        Encoder(tmp_path)


@pytest.mark.parametrize("options", [
    {"threads": 0},
    {"threads": True},
    {"batch_size": -1},
    {"cache_size": -1},
    {"batch_size": 0.5},
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        Encoder(**options)


@pytest.fixture(scope="module")
def encoder():
    if not all((model_directory() / Path(source).name).exists() for source, _, _ in FILES):
        pytest.skip("Prepare optional model with python tools/prepare_encoder.py")
    for dependency in ("numpy", "onnxruntime", "tokenizers"):
        pytest.importorskip(dependency)
    return Encoder()


def test_input_validation(encoder):
    assert encoder.encode([]) == []
    for bad in ("单个字符串", [None], [1], [[]]):
        with pytest.raises(TypeError):
            encoder.encode(bad, query=True)
    with pytest.raises(TypeError):
        encoder.encode(["测试"], query="yes")
    with pytest.raises(ValueError):
        encoder.encode([" \t\n"])


def test_cache_order_isolation_and_eviction(encoder, monkeypatch):
    encoder.clear_cache()
    monkeypatch.setattr(encoder, "_cache_size", 2)
    a, b, c = "列车", "花园", "书店"
    first, second, repeat = encoder.encode([a, b, a], query=True)
    assert first == repeat and first is not repeat and first != second
    first[0] += 1
    assert encoder.encode([a], query=True)[0] == repeat
    assert encoder.encode([a], query=False)[0] != repeat
    assert encoder.encode([c, b], query=True)[1] == second
    assert list(encoder._cache) == [b, c]
    encoder.clear_cache()
    assert not encoder._cache


def test_chunking_preserves_tail_and_query_prefix(encoder, monkeypatch):
    import numpy as np

    observed = []

    def mock_infer(chunks):
        observed.extend(chunks)
        return np.eye(len(chunks), encoder.dimension, dtype=np.float32)

    monkeypatch.setattr(encoder, "_infer", mock_infer)
    text = "山" * 560 + "落日"
    vector = encoder.encode([text], query=True)[0]
    assert len(observed) == 2
    prefix = encoder._instruction
    assert all(chunk[1:len(prefix) + 1] == prefix for chunk in observed)
    assert all(len(chunk) <= 512 for chunk in observed)
    assert any(chunk[-3:-1] == encoder._tokens("落日") for chunk in observed)
    assert len(vector) == encoder.dimension
    lengths = [len(chunk) - len(prefix) - 2 for chunk in observed]
    assert vector[0] / vector[1] == pytest.approx(lengths[0] / lengths[1])
    assert dist(vector, [0.0] * len(vector)) == pytest.approx(1.0, abs=1e-6)
    encoder.clear_cache()


def test_semantic_retrieval(encoder):
    import numpy as np

    memories, queries = corpus()
    encoder.clear_cache()
    docs = np.asarray(encoder.encode([m["text"] for m in memories]), dtype=np.float32)
    qs = np.asarray(encoder.encode([q["text"] for q in queries], query=True), dtype=np.float32)
    for matrix, source in [(docs, memories), (qs, queries)]:
        assert matrix.shape == (len(source), encoder.dimension)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)
    order = np.argsort(-(qs @ docs.T), axis=1, kind="stable")
    ranks = [
        [i + 1 for i, idx in enumerate(row) if memories[idx]["id"] in query["relevant"]]
        for row, query in zip(order, queries)
    ]
    metrics = {
        "top1": float(np.mean([row[0] == 1 for row in ranks])),
        "mrr": float(np.mean([1 / row[0] for row in ranks])),
    }
    for k in (3, 5, 10):
        metrics[f"recall@{k}"] = float(np.mean([
            sum(rank <= k for rank in row) / len(row) for row in ranks
        ]))
    print(json.dumps(metrics))
    # Broad regression guards, not promises for other workloads or hardware.
    assert metrics["top1"] >= 0.75
    assert metrics["recall@5"] >= 0.95
    assert metrics["mrr"] >= 0.82
