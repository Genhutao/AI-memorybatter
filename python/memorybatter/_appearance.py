"""Supplement CLIP with a small color histogram. Also supports model-free comparison."""
from __future__ import annotations

from math import hypot, sqrt
import re

from .vision import rgb_image


PALETTE = ("red", "orange", "yellow", "lime", "green", "jade", "cyan", "azure",
           "blue", "purple", "magenta", "pink", "black", "gray", "white")
_CHINESE = ("红", "橙", "黄", "黄绿", "绿", "翠绿", "青", "天蓝", "蓝", "紫", "品红", "粉", "黑", "灰", "白")


def _unit(values):
    norm = hypot(*values)
    if not norm:
        return [0.0] * len(values)
    return [float(n) / norm for n in values]


def _colors(text):
    words = set(re.findall(r"[a-z]+", text.lower()))
    vector = [0.0] * len(PALETTE)
    # Treat color descriptions as soft evidence. A proper noun like 青鸟
    # should not silently impose a cyan color filter.
    for idx in sorted(range(len(PALETTE)), key=lambda i: -len(_CHINESE[i])):
        word = _CHINESE[idx]
        if PALETTE[idx] in words or word + "色" in text or text.strip() == word:
            vector[idx] = 1
            if idx < 12:
                for neighbor in ((idx + 1) % 12, (idx - 1) % 12):
                    vector[neighbor] = max(vector[neighbor], 0.25)
            text = text.replace(word + "色", "")
    return _unit(vector)


def _histogram(image):
    from PIL import Image
    small = image.resize((32, 32), Image.Resampling.BILINEAR).convert("HSV")
    counts = [0] * len(PALETTE)
    for h, s, v in (small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata()):
        if v < 42:
            idx = 12
        elif s < 34:
            idx = 14 if v > 212 else 13
        else:
            idx = ((h * 12 + 127) // 255) % 12
        counts[idx] += 1
    return [sqrt(n / 1024) for n in counts]


def _layout(image):
    from PIL import Image
    return _unit([c / 127.5 - 1.0 for c in image.resize((8, 8), Image.Resampling.BILINEAR).tobytes()])


class Appearance:
    """A disjoint vector space for images. No document encoder is accepted here."""
    def __init__(self, encoder):
        self.model = None if encoder == "pixels" else encoder
        self.dimension = (self.model.dimension if self.model else 192) + len(PALETTE)
        self.model_id = (self.model.model_id if self.model else "rgb8") + "+hsv15-v1"
        self.scale = 0.26 if self.model else 1.0

    def _combine(self, vision, color, scale):
        # CLIP and the RGB descriptor are unit length. Normalize the joint
        # vector once in the native engine, including custom encoder outputs.
        return [*vision, *(c * scale for c in color)]

    def prepare(self, image):
        from PIL import Image
        if self.model or max(image.size) > 224:
            return image.resize((224, 224), Image.Resampling.BICUBIC)
        return image

    def images(self, images):
        values = self.model.encode_images(images) if self.model else map(_layout, images)
        for image, vector in zip(images, values, strict=True):
            colors = _histogram(image)
            if len(vector) != self.dimension - len(colors) or not any(vector):
                raise ValueError("Invalid visual embedding")
            yield self._combine(vector, colors, self.scale), PALETTE[colors.index(max(colors))]

    def query(self, text, image=None):
        vector = description = None
        if image is not None:
            image = self.prepare(rgb_image(image))
            feat = self.model.encode_image(image) if self.model else _layout(image)
            vector = self._combine(feat, _histogram(image), self.scale)
        if text and text.strip():
            colors = _colors(text)
            if self.model:
                description = self._combine(self.model.encode_text(text), colors, 0.42)
            elif any(colors):
                description = [0.0] * 192 + colors
        if vector is not None and description is not None:
            return _unit([a * 0.7 + b * 0.3 for a, b in zip(_unit(vector), _unit(description), strict=True)])
        return vector if vector is not None else description
