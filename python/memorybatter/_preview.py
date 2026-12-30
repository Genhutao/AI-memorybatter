"""On-demand thumbnails and a standalone, script-free local search results page."""
from __future__ import annotations

import base64
from collections import defaultdict
from contextlib import closing
from html import escape
from io import BytesIO
from pathlib import Path

from ._extract import _pdf, _video
from ._media_ingest import _hash_file
from .vision import open_picture, rgb_image


def _thumbnail(picture, side):
    from PIL import Image
    picture.thumbnail((side, side), Image.Resampling.LANCZOS)
    # Detach from all source metadata (including EXIF and embedded thumbnails).
    return Image.frombytes("RGB", picture.size, picture.convert("RGB").tobytes())


def _key(address):
    if "member" in address:
        return ("member", address["member"])
    if address["type"] == "frame":
        return ("frame", address["frame"])
    if address["type"] == "page":
        return ("page", address["page"])
    if address["type"] == "image":
        return ("image", 0)
    return None


def previews(db, hits, *, max_side=640, unavailable=None):
    if type(max_side) is not int or not 32 <= max_side <= 4096:
        raise ValueError("max_side must be between 32 and 4096")
    sources = defaultdict(list)
    for hit in hits:
        # A caller may have edited the returned dict. Never open arbitrary paths
        # from a supplied result object. Use the current catalog as authority.
        stored = db._text.get(hit["id"])
        if not stored or hit["source"]["id"] != stored["attrs"]["mb.source"]:
            raise ValueError("Hit is stale or not part of this library")
        sources[stored["attrs"]["mb.source"]].append(hit)
    result = {}
    for source_id, group in sources.items():
        manifest = db._manifest(source_id)
        if not manifest or any(h["source"].get("path") != manifest["path"] for h in group):
            raise ValueError("Source path does not match the indexed file")
        path = Path(manifest["path"])
        keys = defaultdict(list)
        for hit in group:
            key = _key(hit["location"])
            if key is not None:
                keys[key].append(hit["id"])
        if not keys:
            continue
        try:
            if _hash_file(path) != manifest["sha256"]:
                raise ValueError("Source changed after indexing, reindex before preview")
            if manifest["kind"] == "image":
                with open_picture(path) as source:
                    for (kind, number), ids in sorted(keys.items()):
                        source.seek(number - 1 if kind == "page" else number)
                        thumb = _thumbnail(rgb_image(source), max_side)
                        result.update(dict.fromkeys(ids, thumb))
                continue
            if manifest["kind"] == "video":
                wanted = {n for kind, n in keys if kind == "frame"}
                candidates = _video(path, 0, len(wanted), None, wanted=wanted)
            elif manifest["kind"] == "pdf":
                wanted = {n for kind, n in keys if kind == "page"}
                candidates = _pdf(path, True, wanted=wanted)
            else:
                from ._office import office
                candidates = office(path, True)
            with closing(candidates):
                for part in candidates:
                    key = _key(part.location)
                    if key in keys and part.image is not None:
                        thumb = _thumbnail(part.image, max_side)
                        result.update(dict.fromkeys(keys.pop(key), thumb))
                        if not keys:
                            break
            if keys:
                raise ValueError("Could not recover all requested preview locations")
        except (OSError, ValueError, ImportError):
            if unavailable is None:
                raise
            unavailable.update(h["id"] for h in group)
    return result


def _position(loc):
    if "start_ms" in loc:
        minutes, ms = divmod(loc["start_ms"], 60000)
        seconds, ms = divmod(ms, 1000)
        return f"{minutes:02}:{seconds:02}.{ms:03}"
    if "row" in loc:
        return (loc.get("sheet", "") + f" 第 {loc['row']} 行").strip()
    for key, label in (("slide", "张幻灯片"), ("page", "页"), ("chapter", "章"),
                       ("paragraph", "段"), ("line", "行")):
        if key in loc:
            return f"第 {loc[key]} {label}"
    if loc.get("width") and loc.get("height"):
        return f"{loc['width']} × {loc['height']}"
    return loc.get("sheet", "全文")


def _card(hit, picture, index, unavailable):
    source, location = hit["source"], hit["location"]
    link = Path(source["path"]).as_uri()
    if source["kind"] in {"audio", "video"} and "start_ms" in location:
        link += f"#t={location['start_ms'] / 1000:.3f}"
    elif source["kind"] == "pdf" and "page" in location:
        link += f"#page={location['page']}"
    name = escape(source["name"])
    extension = escape(source["extension"].upper())
    excerpt = hit.get("text", "").strip()
    if len(excerpt) > 180:
        excerpt = excerpt[:180] + "…"
    if picture is not None:
        output = BytesIO()
        picture.save(output, format="JPEG", quality=85, optimize=True)
        data = base64.b64encode(output.getvalue()).decode("ascii")
        preview = f'<img alt="{name}" src="data:image/jpeg;base64,{data}">'
    else:
        detail = "原文件已变化或预览不可用" if unavailable else excerpt or "未附正文"
        preview = f'<div class="paper"><small>{extension}</small><p>{escape(detail)}</p></div>'
    labels = {"visual": "画面", "text": "文字"}
    signals = " · ".join(labels.get(k, k) for k in hit.get("evidence", {}))
    origin = {"ocr": "OCR", "speech": "语音", "subtitle": "字幕"}.get(location.get("origin"))
    if origin:
        signals = " · ".join(s for s in (signals, origin) if s)
    if location.get("caption_count"):
        caption = "语音" if location["caption_origin"] == "speech" else "字幕"
        signals = " · ".join(s for s in (signals, caption) if s)
    snippet = f'<p class="excerpt">{escape(excerpt)}</p>' if picture and excerpt else ""
    return (f'<article><a href="{escape(link, quote=True)}" rel="noreferrer" title="{name}">'
            f'<div class="preview">{preview}<span class="rank">{index:02}</span></div>'
            f'<div class="info"><small>{extension} <b>·</b> {escape(_position(location))}</small>'
            f'<h2>{name}</h2>{snippet}<footer><span>{escape(signals)}</span>'
            f'<span>得分 {hit["score"]:.3f}</span></footer></div></a></article>')


_CSS = """
*{box-sizing:border-box} body{margin:0;background:#f4f5f3;color:#162d2b;font:15px "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1370px;margin:auto;padding:0 clamp(18px,5vw,68px) 42px}
nav,header,footer,.summary{display:flex;justify-content:space-between;align-items:center;gap:10px}
nav{height:76px;border-bottom:1px solid #d5ddd9;font-weight:650;letter-spacing:.01em}
nav strong{display:flex;align-items:center;font-size:18px;gap:10px}
nav i{width:27px;height:27px;display:block;border-radius:7px;background:linear-gradient(145deg,#1a7064 0 45%,#f4f5f3 45% 51%,#1a7064 51% 68%,#f4f5f3 68% 74%,#d4693f 74%)}
header{padding:40px 0 27px;align-items:end;flex-wrap:wrap}
h1{font-size:clamp(26px,3vw,44px);font-weight:650;letter-spacing:-.03em;margin:6px 0 0;overflow-wrap:anywhere;line-height:1.3}
header div{min-width:0;max-width:100%}small,.summary,nav span,.notice{font-size:13px;color:#59706b;font-weight:500}
.summary{gap:16px;white-space:nowrap}.summary strong{font-size:21px;color:#146d60;font-variant-numeric:tabular-nums}
section{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(315px,100%),1fr));gap:21px}
article{background:white;border-radius:13px;overflow:hidden;border:1px solid #dce3df;min-width:0}
a{display:flex;flex-direction:column;color:inherit;text-decoration:none;height:100%}
article:hover,article:focus-within{border-color:#258878;box-shadow:0 4px 17px #183c3112}
.preview{aspect-ratio:16/10;position:relative;background:#e4eae6;overflow:hidden}
img{width:100%;height:100%;object-fit:contain;display:block}.rank{position:absolute;left:12px;top:12px;border-radius:6px;background:#102f2ded;color:#fff;padding:5px 8px;font:12px monospace}
.paper{position:absolute;top:13%;left:13%;right:13%;bottom:0;padding:19px 22px;background:#fffdf9;border-radius:4px 4px 0 0;box-shadow:0 0 15px #153c3314;overflow:hidden}
.paper small{font-weight:700;letter-spacing:.13em;color:#b45b35}.paper p{font:15px/1.7 Georgia,"Microsoft YaHei",serif;margin:10px 0;white-space:pre-line;overflow-wrap:anywhere}
.info{display:flex;flex-direction:column;flex:1;padding:17px 18px 14px}.info small{color:#147567;font-variant-numeric:tabular-nums}
h2{font-size:18px;margin:6px 0 14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600}
.excerpt{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;font-size:13px;line-height:1.6;margin:0 0 12px;color:#48645f;overflow-wrap:anywhere}
footer{border-top:1px solid #eef1ee;margin-top:auto;padding-top:12px;color:#657974;font-size:13px;font-variant-numeric:tabular-nums}
b{padding:0 3px}.notice{margin-top:27px;line-height:1.7}
@media(max-width:480px){header{padding-top:26px}.summary{width:100%;justify-content:flex-start}nav{height:63px}}
"""


def write_results(db, result, destination, *, title):
    target = Path(destination).expanduser()
    if target.suffix.lower() not in (".htm", ".html"):
        raise ValueError("Use an .html destination")
    if target.exists():
        raise FileExistsError(target)
    hits = result["hits"]
    if len(hits) > 100:
        raise ValueError("Preview pages are limited to 100 hits")
    unavailable = set()
    thumbs = previews(db, hits, unavailable=unavailable)
    cards = "".join(_card(hit, thumbs.get(hit["id"]), i, hit["id"] in unavailable)
                    for i, hit in enumerate(hits, 1))
    if not cards:
        cards = "<p>没有匹配结果。请检查检索条件。</p>"
    files = len({hit["source"]["id"] for hit in hits})
    title = escape(str(title))
    body = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title} · MemoryBatter</title><style>{_CSS}</style>
<main>
<nav><strong><i></i>MemoryBatter</strong><span>本地检索报告</span></nav>
<header><div><small>检索内容</small><h1>{title}</h1></div>
<div class="summary"><span><strong>{len(hits)}</strong> 条命中</span><span><strong>{files}</strong> 个文件</span></div></header>
<section>{cards}</section>
<p class="notice">点击结果可打开本机原文件。得分用于本次排序。此报告包含本地路径、预览和正文片段，请妥善保管。</p>
</main></html>"""
    with target.open("x", encoding="utf-8") as stream:
        stream.write(body)
    return target
