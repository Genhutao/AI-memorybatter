"""Offline Chinese CLIP image/text embeddings and optional screenshot OCR.

This module never opens the network. The model downloader is a separate command.
"""
from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import os
from pathlib import Path
from threading import RLock

from .encoder import valid_file

MODEL = "Xenova/chinese-clip-vit-base-patch16"
REVISION = "f26904860903e70e050b8f48255e5f48401816e9"
FILES = (
    ("tokenizer.json", 439124, "7dfbf1966ebf99d471c3796e9b457329d2b2182b817e144f1e904b957745c839"),
    ("onnx/model_quantized.onnx", 190842404, "a2c2849329eafb24100acec5a9421a39f8cb445296444c5c98855b69e5e7a751"),
)
# Optional subgraphs extracted locally from the verified joint ONNX, never downloaded.
TOWERS = {
    "text": (103359491, "8ba0bc932efb6de0e012fe4a5b279b8b21799ac820f485706440884d6cc7dc19"),
    "image": (87482805, "c03aa8b1529057c0c2294a204eb898b40d33ba00b6d9c700c3800403ecf7c782"),
}
MAX_PIXELS = 40_000_000


def vision_directory(model_dir=None) -> Path:
    configured = model_dir or os.environ.get("MEMORYBATTER_VISION_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    root = Path(__file__).resolve().parents[2]
    if not (root / "tools" / "prepare_vision.py").is_file():
        root = Path.cwd()
    return root / ".models" / "chinese-clip-vit-base-patch16"


def check_pixels(width, height):
    if min(width, height) <= 0 or width * height > MAX_PIXELS:
        raise ValueError(f"Unsupported image dimensions {width} x {height}, limit {MAX_PIXELS} pixels")


def open_picture(path):
    """Open a local image without changing the host application's Pillow plugins."""
    from PIL import Image
    path = Path(path).expanduser()
    if path.suffix.lower() in (".heic", ".heif"):
        try:
            from pillow_heif import HeifImageFile
        except ImportError as exc:
            raise ImportError("Install pillow-heif to read HEIC or HEIF photos") from exc
        try:
            return HeifImageFile(path)
        except SyntaxError as exc:
            raise ValueError("Invalid HEIC or HEIF photo") from exc
    return Image.open(path)


def rgb_image(value):
    """Decode a local filename or copy an in-memory Pillow image in display orientation."""
    from PIL import Image, ImageOps

    def convert(image):
        check_pixels(*image.size)
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            result = Image.new("RGB", rgba.size, "white")
            result.paste(rgba, mask=rgba.getchannel("A"))
            return result
        return image.convert("RGB")

    if isinstance(value, Image.Image):
        return convert(value)
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError("Expected a local image path or a Pillow image")
    with open_picture(value) as image:
        return convert(image)


class VisionEncoder:
    """Chinese CLIP with separate bounded text and image query caches.

    With both subgraphs present, a text query does not load or run the image
    encoder. A verified joint model also works without the optional ONNX tools.
    Passage inference defaults to one window at a time. Dynamic quantization
    can otherwise make a passage's vector depend on unrelated batch members.
    """
    dimension = 512
    model_id = f"{MODEL}@{REVISION}/model_quantized.onnx:rgb224-v1"

    def __init__(self, model_dir=None, *, threads=2, batch_size=4, cache_size=256, passage_batch_size=1):
        for name, value, minimum in (("threads", threads, 1), ("batch_size", batch_size, 1),
                                     ("cache_size", cache_size, 0)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if type(passage_batch_size) is not int or not 1 <= passage_batch_size <= 64:
            raise ValueError("passage_batch_size must be an integer from 1 to 64")
        self.directory = vision_directory(model_dir)
        token, size, digest = FILES[0]
        if not valid_file(self.directory / token, size, digest):
            raise FileNotFoundError("Missing or invalid vision tokenizer. Run python -m memorybatter.prepare_vision")
        self.split = all(valid_file(self.directory / f"{key}.onnx", *meta) for key, meta in TOWERS.items())
        if not self.split:
            name, size, digest = FILES[1]
            if not valid_file(self.directory / Path(name).name, size, digest):
                raise FileNotFoundError("Missing or invalid vision model. Run python -m memorybatter.prepare_vision")
        try:
            import numpy as np
            import onnxruntime as ort
            from PIL import Image
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError("Install the vision extra or python/requirements-media.txt") from exc
        self._np, self._ort = np, ort
        self._resample = Image.Resampling.BICUBIC
        self._tokenizer = Tokenizer.from_file(str(self.directory / token))
        self._tokenizer.enable_truncation(max_length=128)
        self._passages = Tokenizer.from_file(str(self.directory / token))
        # Two special tokens around each overlapping 64-token passage. Offsets
        # stay relative to the original text, including mixed Chinese and Latin.
        self._passages.enable_truncation(max_length=66, stride=16)
        self._lock = RLock()
        self._sessions = {}
        self._threads = threads
        self.batch_size = batch_size
        self.passage_batch_size = passage_batch_size
        self._cache_size = cache_size
        self._cache = OrderedDict()
        self._mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self._std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def _session(self, tower):
        key = tower if self.split else "model_quantized"
        with self._lock:
            if key not in self._sessions:
                path = self.directory / f"{key}.onnx"
                meta = TOWERS[key] if self.split else FILES[1][1:]
                # Check again on lazy initialization, including after a model swap.
                if not valid_file(path, *meta):
                    raise ValueError(f"Vision model integrity check failed for {path}")
                options = self._ort.SessionOptions()
                options.intra_op_num_threads = self._threads
                options.inter_op_num_threads = 1
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self._sessions[key] = self._ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"])
            return self._sessions[key]

    def _run(self, tower, inputs):
        np = self._np
        if not self.split:
            if tower == "image":
                inputs.update(input_ids=np.array([[101, 102]], dtype=np.int64),
                              attention_mask=np.ones((1, 2), dtype=np.int64))
            else:
                inputs["pixel_values"] = np.zeros((1, 3, 224, 224), dtype=np.float32)
        output = self._session(tower).run([tower + "_embeds"], inputs)[0]
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        if output.shape[1:] != (self.dimension,) or not np.all(np.isfinite(norms) & (norms > 0)):
            raise RuntimeError("Invalid CLIP embedding")
        return (output / norms).tolist()

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def _cached(self, key, function):
        if self._cache_size == 0:
            return function()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key].copy()
        row = function()
        with self._lock:
            self._cache[key] = row.copy()
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return row

    def encode_text(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 16384:
            raise ValueError("A nonempty visual description up to 16384 UTF-8 bytes is required")
        text = text.strip().lower()

        def run():
            ids = self._tokenizer.encode(text).ids
            if len(ids) <= 2:
                raise ValueError("Description must contain at least one token")
            array = self._np.array([ids], dtype=self._np.int64)
            return self._run("text", {"input_ids": array, "attention_mask": self._np.ones_like(array)})[0]

        return self._cached(("text", text), run)

    def _resize(self, image):
        return rgb_image(image).resize((224, 224), self._resample)

    def _passage_vectors(self, batch):
        np = self._np
        size = max(len(ids) for _, _, _, ids in batch)
        tokens = np.zeros((len(batch), size), dtype=np.int64)
        mask = np.zeros_like(tokens)
        for row, (_, _, _, ids) in enumerate(batch):
            tokens[row, :len(ids)] = ids
            mask[row, :len(ids)] = 1
        vectors = self._run("text", {"input_ids": tokens, "attention_mask": mask})
        for (i, start, end, _), vector in zip(batch, vectors, strict=True):
            yield i, start, end, vector

    def encode_passages(self, texts):
        """Stream (input index, start, end, CLIP vector) without caching document text."""
        if isinstance(texts, str):
            raise TypeError("Pass an iterable of strings")
        batch = []
        for i, text in enumerate(texts):
            if not isinstance(text, str) or len(text) > 16384:
                raise ValueError("Expected text fragments of at most 16384 characters")
            encoded = self._passages.encode(text)
            for part in (encoded, *encoded.overflowing):
                ids = part.ids
                if len(ids) <= 2:
                    continue
                offsets = part.offsets
                batch.append((i, offsets[1][0], offsets[-2][1], ids))
                if len(batch) == self.passage_batch_size:
                    yield from self._passage_vectors(batch)
                    batch.clear()
        if batch:
            yield from self._passage_vectors(batch)

    def _images(self, images):
        np = self._np
        pixels = np.stack([np.asarray(img, dtype=np.float32) for img in images])
        pixels = (pixels / 255.0 - self._mean) / self._std
        return self._run("image", {"pixel_values": np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))})

    def encode_image(self, image) -> list[float]:
        """Encode a reference query. Only the hash of the resized pixels is cached."""
        resized = self._resize(image)
        key = ("image", sha256(resized.tobytes()).digest())
        return self._cached(key, lambda: self._images([resized])[0])

    def encode_images(self, images) -> list[list[float]]:
        """Stream images in small batches. Ingested file pixels never enter the query cache."""
        if isinstance(images, (str, os.PathLike)):
            raise TypeError("Pass an iterable of images or use encode_image")
        rows, batch = [], []
        for image in images:
            batch.append(self._resize(image))
            if len(batch) == self.batch_size:
                rows.extend(self._images(batch))
                batch.clear()
        if batch:
            rows.extend(self._images(batch))
        return rows


class OCR:
    """Local Chinese and Latin text recognition with RapidOCR. No remote calls."""

    def __init__(self, *, min_confidence=0.5, threads=2):
        if not 0 <= min_confidence <= 1 or type(threads) is not int or threads < 1:
            raise ValueError("Expected confidence in [0, 1] and a positive thread count")
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise ImportError("Install the ocr extra or rapidocr-onnxruntime") from exc
        self._model = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1,
                               det_limit_side_len=1536, det_limit_type="max",
                               text_score=min_confidence)
        self.min_confidence = min_confidence
        self._lock = RLock()

    def recognize(self, image) -> str:
        import numpy as np
        from PIL import Image, ImageOps
        rgb = rgb_image(image)
        # Do not magnify a narrow banner to a multi-megapixel detection canvas.
        # Padding also keeps the shortest edge above the model's stride.
        rgb.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        width, height = rgb.size
        short = max(64, max(width, height) // 7)
        if min(width, height) < short:
            rgb = ImageOps.pad(rgb, (max(short, width), max(short, height)), color="white")
        bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
        with self._lock:
            lines, _ = self._model(bgr)
        return "\n".join(line[1] for line in (lines or []) if float(line[2]) >= self.min_confidence)
