"""Local file extraction. Every segment carries an address in the source."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from fractions import Fraction
from html import unescape
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
import re
from typing import Any

from .vision import check_pixels, open_picture, rgb_image

TEXT = set("txt md markdown rst log json jsonl ndjson yaml yml toml ini cfg xml py rs js ts css sql tex".split())
TABLES = {"csv", "tsv"}
HTML = {"html", "htm", "xhtml"}
PACKAGES = {"docx", "pptx", "xlsx", "odt", "odp", "ods", "epub"}
IMAGES = set("png apng jpg jpeg jpe jfif jp2 bmp webp gif tif tiff avif heic heif ico tga ppm pgm pbm".split())
VIDEO = set("mp4 mov m4v mkv webm avi mpeg mpg mts m2ts flv wmv ogv".split())
AUDIO = set("mp3 wav flac m4a aac ogg opus wma".split())
CAPTIONS = {"vtt", "srt"}
KINDS = {ext: kind for kind, extensions in (
    ("text", TEXT), ("html", HTML), ("table", TABLES | {"xlsx", "ods"}),
    ("document", {"docx", "odt"}), ("slides", {"pptx", "odp"}),
    ("pdf", {"pdf"}), ("image", IMAGES), ("video", VIDEO), ("audio", AUDIO),
    ("subtitle", CAPTIONS), ("ebook", {"epub"}),
) for ext in extensions}
MAX_TEXT_BYTES = 64 << 20
MAX_DOCUMENT_BYTES = 256 << 20
MAX_PARTS = 100_000
MAX_PAGES = 4_096
_VIDEO_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,flv,asf,ogg"


@dataclass
class Segment:
    text: str = ""
    location: dict = field(default_factory=dict)
    image: Any = None
    origin: str = "text"
    caption: str = ""


def read_text(path: Path, encoding=None) -> str:
    if path.stat().st_size > MAX_TEXT_BYTES:
        raise ValueError("Text file exceeds 64 MiB, split it before ingestion")
    raw = path.read_bytes()
    if encoding:
        value = raw.decode(encoding)
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        value = raw.decode("utf-16")
    else:
        try:
            value = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            value = raw.decode("gb18030")
    if "\0" in value:
        raise ValueError("Unexpected NUL in text source, check encoding and file type")
    return value.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def chunks(segment, size, overlap):
    """Split long text at natural boundaries; retain overlap and character offsets."""
    text = segment.text.replace("\0", " ")
    if len(text) <= size:
        yield replace(segment, text=text)
        return
    is_text = segment.location.get("type") == "lines"
    line = 1
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            lo = start + max(size // 2, overlap + 1)
            pivot = max(text.rfind(sep, lo, end) for sep in ("\n", "。", "！", "？", ". ", " "))
            if pivot >= lo:
                end = pivot + 1
        address = dict(segment.location, char_start=start, char_end=end)
        if is_text:
            address.update(line=line, last_line=line + text.count("\n", start, end - 1))
        yield replace(segment, text=text[start:end], location=address,
                      image=segment.image if start == 0 else None)
        if end == len(text):
            break
        if is_text:
            line += text.count("\n", start, end - overlap)
        start = end - overlap


class _Content(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self.ignored += 1
        elif not self.ignored and tag in ("br", "p", "li", "tr", "div", "section", "article", "h1", "h2", "h3"):
            self.parts.append("\n")
        elif tag == "img" and not self.ignored:
            self.parts.append(" " + (dict(attrs).get("alt") or "") + " ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template"):
            self.ignored = max(0, self.ignored - 1)
        elif not self.ignored:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


_TIMESTAMP = r"(?:(?:\d{1,4}):)?[0-5]?\d:[0-5]\d[.,]\d{3}"
_TIMING = re.compile(rf"^({_TIMESTAMP})\s*-->\s*({_TIMESTAMP})(?:[ \t]+.*)?$")


def _ms(stamp):
    h, m, s, ms = ([0] + [int(x) for x in re.split("[:,.]", stamp)])[-4:]
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def captions(path, encoding=None):
    """Preserve the half-open time span of each SRT or WebVTT cue."""
    count = 0
    for block in re.split(r"\n[ \t]*\n+", read_text(path, encoding).strip()):
        rows = block.strip().splitlines()
        if not rows or rows[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        i = 0 if "-->" in rows[0] else 1
        match = _TIMING.match(rows[i].strip()) if i < len(rows) else None
        if not match:
            raise ValueError(f"Invalid caption timing near cue {count + 1}")
        start, end = map(_ms, match.groups())
        if start >= end:
            raise ValueError("Caption end must follow start")
        text = unescape(re.sub("<[^>]*>", "", "\n".join(rows[i + 1:]))).strip()
        if text:
            count += 1
            yield Segment(text, {"type": "cue", "cue": count, "start_ms": start, "end_ms": end},
                          origin="subtitle")
    if count == 0:
        raise ValueError("No subtitle cues found")


def _images(path, pixels, max_frames):
    with open_picture(path) as image:
        start = 0
        for i in range(max_frames + 1):
            try:
                image.seek(i)
            except EOFError:
                break
            if i == max_frames:
                raise ValueError("Image sequence exceeds max_frames")
            check_pixels(*image.size)
            address = {"type": "image", "width": image.width, "height": image.height}
            if getattr(image, "is_animated", False):
                if image.format in ("TIFF", "HEIF"):
                    address.update(type="page", page=i + 1)
                else:
                    duration = max(1, int(image.info.get("duration", 100)))
                    address.update(type="frame", frame=i, start_ms=start, end_ms=start + duration)
                    start += duration
            rendered = rgb_image(image) if pixels else None
            if rendered is not None:
                address.update(width=rendered.width, height=rendered.height)
            yield Segment(location=address, image=rendered, origin="image")


def _video(path, every_ms, max_frames, scene_threshold, *, wanted=None):
    """Decode in presentation order. Preserve actual PTS for variable-rate video."""
    import av
    from PIL import ImageChops, ImageStat
    # Accept local video containers only. Never follow playlists or remote protocols.
    opts = {"protocol_whitelist": "file", "format_whitelist": _VIDEO_FORMATS}
    with av.open(str(path), mode="r", options=opts) as container:
        if not container.streams.video:
            raise ValueError("No video stream in file")
        stream = container.streams.video[0]
        check_pixels(stream.width, stream.height)
        stream.thread_count = 2
        # Audio, captions and pictures need one zero. When audio starts first,
        # subtracting the first *video* timestamp would move every shot early.
        base = (Fraction(container.start_time, av.time_base) if container.start_time is not None
                else stream.start_time * stream.time_base if stream.start_time is not None else None)
        rate = float(stream.average_rate or 0)
        previous, next_ms, kept, last = None, 0, 0, -1
        for index, frame in enumerate(container.decode(stream)):
            check_pixels(frame.width, frame.height)
            if wanted is not None and index not in wanted:
                continue
            if frame.pts is not None and frame.time_base is not None:
                pts = frame.pts * frame.time_base
                if base is None:
                    base = pts
                ms = max(0, round((pts - base) * 1000))
            elif rate > 0:
                ms = round(index * 1000 / rate)
            else:
                raise ValueError("Video has neither usable timestamps nor a frame rate")
            if ms < last:
                raise ValueError("Non-monotone video presentation timestamps")
            last = ms
            cut = False
            if scene_threshold is not None:
                thumb = frame.reformat(width=32, height=18, format="rgb24").to_image()
                if previous is not None:
                    delta = ImageStat.Stat(ImageChops.difference(thumb, previous)).mean
                    cut = sum(delta) / (255 * 3) >= scene_threshold
                previous = thumb
            if ms < next_ms and not cut:
                continue
            if kept >= max_frames:
                raise ValueError("Video exceeds max_frames, increase every_ms or max_frames")
            kept += 1
            next_ms = ms + every_ms
            image = frame.to_image()
            angle = int(getattr(frame, "rotation", 0) or 0)
            if angle % 360 in (90, 180, 270):
                image = image.rotate(angle, expand=True)
            yield Segment(location={"type": "frame", "frame": index, "start_ms": ms,
                                    "width": image.width, "height": image.height, "scene_cut": cut},
                          image=image, origin="frame")
        if not kept:
            raise ValueError("No decodable frames")


_PDF_INVALID = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]")


def _pdf_unicode_font(page):
    # Some predefined CID CMaps have no ToUnicode stream. Depending on the
    # reader, even a perfectly readable short label may turn into printable
    # gibberish, without generating any replacement or control characters.
    resources = page.get("/Resources")
    if resources is None:
        return False
    resources = resources.get_object()
    fonts = resources.get("/Font") if isinstance(resources, dict) else None
    if fonts is None:
        return False
    fonts = fonts.get_object()
    if isinstance(fonts, dict):
        for entry in fonts.values():
            font = entry.get_object()
            if not isinstance(font, dict) or "/ToUnicode" in font:
                continue
            encoding = font.get("/Encoding")
            if isinstance(encoding, str) and encoding.startswith(("/UniGB-", "/UniCNS-", "/UniJIS-", "/UniKS-")):
                return True
    return False


def _pdfium_text(view):
    layer = view.get_textpage()
    try:
        return layer.get_text_bounded().replace("\r\n", "\n").strip()
    finally:
        layer.close()


def pdf_needs_ocr(text):
    # Avoid discarding a useful long page over a single missing glyph.
    return bool(_PDF_INVALID.search(text)) and sum(1 for _ in _PDF_INVALID.finditer(text)) * 32 >= len(text)


def _pdf(path, pixels, *, wanted=None):
    from pypdf import PdfReader
    pdf = PdfReader(path)
    renderer = None
    try:
        if pdf.is_encrypted and not pdf.decrypt(""):
            raise ValueError("Password-protected PDFs must be unlocked before import")
        if len(pdf.pages) > MAX_PAGES:
            raise ValueError("PDF exceeds page limit")
        for i, page in enumerate(pdf.pages):
            if wanted is not None and i + 1 not in wanted:
                continue
            text = ""
            alternate = False
            if wanted is None:
                try:
                    text = (page.extract_text() or "").strip()
                except UnicodeError:
                    alternate = True
                else:
                    alternate = bool(_PDF_INVALID.search(text)) or _pdf_unicode_font(page)
            if (pixels or alternate) and renderer is None:
                try:
                    import pypdfium2
                except ImportError:
                    if pixels:
                        raise
                else:
                    renderer = pypdfium2.PdfDocument(path)
                    if len(renderer) != len(pdf.pages):
                        raise ValueError("Inconsistent PDF page count")
            image = None
            if renderer is not None and (pixels or alternate):
                view = renderer[i]
                try:
                    if alternate:
                        try:
                            other = _pdfium_text(view)
                        except (pypdfium2.PdfiumError, UnicodeError):
                            other = ""
                        if other and not _PDF_INVALID.search(other):
                            text = other
                    if pixels:
                        width, height = view.get_size()
                        if min(width, height) <= 0:
                            raise ValueError("Invalid PDF page size")
                        scale = min(2.0, 1800 / max(width, height))
                        bitmap = view.render(scale=scale)
                        try:
                            image = bitmap.to_pil().convert("RGB").copy()
                        finally:
                            bitmap.close()
                finally:
                    view.close()
            location = {"type": "page", "page": i + 1}
            if image is not None:
                location.update(width=image.width, height=image.height)
            yield Segment(text, location, image, "pdf")
    finally:
        if renderer is not None:
            renderer.close()
        pdf.close()


def _subtitle_text(rect):
    # Some PyAV versions cannot represent multibyte characters through
    # AssSubtitle.dialogue. Read FFmpeg's UTF-8 ASS event bytes directly.
    value = getattr(rect, "ass", None)
    if value:
        if isinstance(value, bytes):
            value = value.decode("utf8")
        text = value.split(",", 8)[-1]
        text = re.sub(r"\{\\[^}]*\}", "", text)
        return text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ").strip()
    text = getattr(rect, "text", "") or ""
    return (text.decode("utf8") if isinstance(text, bytes) else text).strip()


def _embedded_cues(path, track):
    import av
    opts = {"protocol_whitelist": "file", "format_whitelist": _VIDEO_FORMATS}
    with av.open(str(path), mode="r", options=opts) as container:
        if track >= len(container.streams.subtitles):
            raise ValueError(f"Missing embedded subtitle track {track}")
        stream = container.streams.subtitles[track]
        if stream.codec_context.name not in {"ass", "ssa", "srt", "subrip", "mov_text", "webvtt", "text"}:
            raise ValueError("Choose a text subtitle track or supply an SRT or WebVTT sidecar")
        zero = Fraction(container.start_time or 0, av.time_base)
        count = 0
        for packet in container.demux(stream):
            if not packet.size:
                continue
            lines = []
            for item in packet.decode():
                for rect in getattr(item, "rects", (item,)):
                    line = _subtitle_text(rect)
                    if line:
                        lines.append(line)
            if not lines:
                continue
            if packet.pts is None or not packet.time_base or not packet.duration or packet.duration < 0:
                raise ValueError("Embedded captions need explicit start and end times")
            start = max(0, round((packet.pts * packet.time_base - zero) * 1000))
            end = round(((packet.pts + packet.duration) * packet.time_base - zero) * 1000)
            if end <= start:
                continue
            count += 1
            yield Segment("\n".join(lines), {"type": "cue", "cue": count, "subtitle_track": track,
                                              "start_ms": start, "end_ms": end}, origin="subtitle")
        if not count:
            raise ValueError("No timed text in embedded subtitle track")


def _transcript(path, subtitles, subtitle_track, encoding, transcriber):
    if subtitles is not None:
        yield from captions(subtitles, encoding)
    elif subtitle_track is not None:
        yield from _embedded_cues(path, subtitle_track)
    elif transcriber is not None:
        for i, part in enumerate(transcriber.transcribe(path), 1):
            start, end = part["start_ms"], part["end_ms"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError("Invalid speech time span")
            yield Segment(part["text"], {"type": "cue", "cue": i, "start_ms": start,
                                         "end_ms": end}, origin="speech")


def _aligned_frames(frames, transcript):
    """Sweep half-open cue intervals in presentation order. Keep original cues too."""
    cues = []
    characters = 0
    for cue in transcript:
        characters += len(cue.text)
        if len(cues) == MAX_PARTS or characters > MAX_TEXT_BYTES:
            raise ValueError("Transcript exceeds alignment limits")
        cues.append(cue)
    ordered = sorted(cues, key=lambda item: item.location["start_ms"])
    pending = 0
    active = []
    for frame in frames:
        stamp = frame.location["start_ms"]
        active = [c for c in active if stamp < c.location["end_ms"]]
        while pending < len(ordered) and ordered[pending].location["start_ms"] <= stamp:
            cue = ordered[pending]
            pending += 1
            if stamp < cue.location["end_ms"]:
                active.append(cue)
        if active:
            if sum(len(c.text) + 1 for c in active) > 16385:
                raise ValueError("Aligned frame text exceeds 16384 characters")
            location = dict(frame.location, caption_origin=active[0].origin, caption_count=len(active))
            if "subtitle_track" in active[0].location:
                location["subtitle_track"] = active[0].location["subtitle_track"]
            frame = replace(frame, caption="\n".join(c.text for c in active), location=location)
        yield frame
    yield from cues


def extract(path, *, pixels, encoding=None, every_ms=2000, max_frames=4096,
            scene_threshold=0.24, subtitles=None, subtitle_track=None, transcriber=None, align_captions=False):
    ext = path.suffix.lower().lstrip(".")
    if ext not in KINDS:
        raise ValueError(f"Unsupported file extension: {path.suffix}")
    if ext in PACKAGES or ext == "pdf":
        if path.stat().st_size > MAX_DOCUMENT_BYTES:
            raise ValueError("Document exceeds 256 MiB limit")
    if ext in TEXT:
        text = read_text(path, encoding)
        yield Segment(text, {"type": "lines", "line": 1, "last_line": max(1, text.rstrip("\n").count("\n") + 1)})
    elif ext in HTML:
        parser = _Content()
        parser.feed(read_text(path, encoding))
        parser.close()
        yield Segment("\n".join(p.strip() for p in "".join(parser.parts).splitlines() if p.strip()),
                      {"type": "html"}, origin="html")
    elif ext in TABLES:
        reader = csv.reader(StringIO(read_text(path, encoding)), delimiter="\t" if ext == "tsv" else ",")
        for row, values in enumerate(reader, 1):
            if any(v.strip() for v in values):
                yield Segment("\t".join(values), {"type": "row", "row": row}, origin="table")
    elif ext in CAPTIONS:
        yield from captions(path, encoding)
    elif ext in IMAGES:
        yield from _images(path, pixels, max_frames)
    elif ext in PACKAGES:
        from ._office import office
        yield from office(path, pixels)
    elif ext == "pdf":
        yield from _pdf(path, pixels)
    elif ext in VIDEO or ext in AUDIO:
        transcript = _transcript(path, subtitles, subtitle_track, encoding, transcriber)
        has_text = subtitles is not None or subtitle_track is not None or transcriber is not None
        if ext in VIDEO and pixels:
            frames = _video(path, every_ms, max_frames, scene_threshold)
            if align_captions and has_text:
                yield from _aligned_frames(frames, transcript)
                return
            yield from frames
        yield from transcript
        if not has_text and (ext in AUDIO or not pixels):
            raise ValueError("Provide a subtitle file or speech recognizer, or enable video vision/OCR")
