"""Optional, offline Chinese sentence encoder. Importing it needs only Python."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
# Source path, byte length and SHA-256 of the exact tokenizer/weights pair.
FILES = (
    ("tokenizer.json", 439125, "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
    (
        "onnx/model_quantized.onnx",
        24010842,
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    ),
)
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
_CLS, _SEP, _MAX_TOKENS = 101, 102, 512


def model_directory(model_dir: str | Path | None = None) -> Path:
    """Find the model in a source checkout or relative to an installed client."""
    configured = model_dir or os.environ.get("MEMORYBATTER_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    root = checkout if (checkout / "tools" / "prepare_encoder.py").is_file() else Path.cwd()
    return root / ".models" / "bge-small-zh-v1.5"


def valid_file(path: Path, size: int, sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == sha256


class Encoder:
    """BGE-small-zh-v1.5, quantized ONNX, normalized CLS embeddings.

    Construction verifies local files and never downloads anything. Each instance
    owns its bounded query cache. Document texts are never added to that cache.
    """

    dimension = 512
    model_id = f"Xenova/bge-small-zh-v1.5@{REVISION}/model_quantized.onnx"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        batch_size: int = 16,
        threads: int = 1,
        cache_size: int = 256,
        query_instruction: str = QUERY_INSTRUCTION,
    ):
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("threads", threads, 1),
            ("cache_size", cache_size, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(query_instruction, str):
            raise TypeError("query_instruction must be a string")
        directory = model_directory(model_dir)
        for source, size, digest in FILES:
            path = directory / Path(source).name
            hint = f'python -m memorybatter.prepare_encoder --dir "{directory}"'
            if not path.is_file():
                raise FileNotFoundError(f"Missing model file {path}. Run {hint}")
            if not valid_file(path, size, digest):
                raise ValueError(f"Model integrity check failed for {path}. Run {hint}")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "For offline encoding, install the semantic extra or run "
                "python -m pip install numpy onnxruntime tokenizers"
            ) from exc
        self._np = np
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._instruction = self._tokens(query_instruction)
        if len(self._instruction) > _MAX_TOKENS - 3:
            raise ValueError("query_instruction leaves no room for text")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(directory / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._batch_size = batch_size
        self._cache_size = cache_size
        # Reuse the immutable Python floats on hits. A shallow list copy protects
        # cached data without boxing all 512 components on each lookup.
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = Lock()

    def clear_cache(self) -> None:
        """Release any query texts and vectors kept for reuse."""
        with self._lock:
            self._cache.clear()

    def _tokens(self, text: str) -> list[int]:
        # The pinned tokenizer treats capitalized Latin names as [UNK].
        return self._tokenizer.encode(text.lower(), add_special_tokens=False).ids

    def _infer(self, inputs: list[list[int]]) -> np.ndarray:
        np = self._np
        ids = np.zeros((len(inputs), max(map(len, inputs))), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, tokens in enumerate(inputs):
            ids[i, :len(tokens)] = tokens
            mask[i, :len(tokens)] = 1
        outputs = self._session.run(
            ["last_hidden_state"],
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )
        vectors = outputs[0][:, 0, :]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise RuntimeError("Encoder returned an invalid embedding")
        return vectors / norms

    def _encode_batch(self, texts: list[str], query: bool) -> np.ndarray:
        np = self._np
        prefix = self._instruction if query else []
        window = _MAX_TOKENS - 2 - len(prefix)
        # Split long inputs instead of silently discarding the end of a memory.
        chunks: list[tuple[int, int, list[int]]] = []
        for i, text in enumerate(texts):
            tokens = self._tokens(text)
            if not tokens:
                raise ValueError("Text must contain at least one token")
            for start in range(0, len(tokens), window):
                piece = tokens[start:start + window]
                chunks.append((i, len(piece), [_CLS, *prefix, *piece, _SEP]))
        if len(chunks) == len(texts):
            return self._infer([item[2] for item in chunks])
        # Group by length to avoid padding short texts up to full context windows.
        chunks.sort(key=lambda item: item[1])
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for start in range(0, len(chunks), self._batch_size):
            part = chunks[start:start + self._batch_size]
            rows = self._infer([item[2] for item in part])
            for (i, count, _), row in zip(part, rows):
                result[i] += row * count
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise RuntimeError("Combined embedding is invalid")
        return result / norms

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        """Encode documents or queries in order, returning independent lists."""
        if not isinstance(query, bool):
            raise TypeError("query must be a bool")
        if not isinstance(texts, (list, tuple)):
            raise TypeError("texts must be a list of strings")
        use_cache = query and self._cache_size > 0
        if use_cache and len(texts) == 1 and isinstance(texts[0], str):
            with self._lock:
                cached = self._cache.get(texts[0])
                if cached is not None:
                    self._cache.move_to_end(texts[0])
                    return [cached.copy()]
        if any(not isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot encode empty text")
        output = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start:start + self._batch_size]
            found: dict[str, list[float]] = {}
            missing = dict.fromkeys(batch)
            if use_cache:
                with self._lock:
                    for text in batch:
                        if text in self._cache:
                            found[text] = self._cache[text]
                            self._cache.move_to_end(text)
                            missing.pop(text, None)
            if missing:
                rows = self._encode_batch(list(missing), query).tolist()
                found.update(zip(missing, rows))
                if use_cache:
                    with self._lock:
                        for text in missing:
                            if len(text) <= 4096:
                                self._cache[text] = found[text]
                                self._cache.move_to_end(text)
                        while len(self._cache) > self._cache_size:
                            self._cache.popitem(last=False)
            output.extend(found[text].copy() for text in batch)
        return output
