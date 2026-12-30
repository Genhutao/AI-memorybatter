"""Read Office, OpenDocument and EPUB packages without following external links."""
from __future__ import annotations

from io import BytesIO
import posixpath
import re
from urllib.parse import unquote
from zipfile import ZipFile

from defusedxml import ElementTree as XML

from ._extract import MAX_DOCUMENT_BYTES, Segment, _Content
from .vision import rgb_image

_MAX_XML = 48 << 20
_MAX_MEMBERS = 20_000
_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff")


def _name(tag):
    return tag.rsplit("}", 1)[-1]


def _attr(element, name, default=""):
    return next((v for k, v in element.attrib.items() if _name(k) == name), default)


def _text(element):
    return "".join(part.text or "" for part in element.iter() if _name(part.tag) == "t")


def _parts(root, name):
    return (item for item in root.iter() if _name(item.tag) == name)


def _xml(package, member):
    info = package.getinfo(member)
    if info.file_size > _MAX_XML:
        raise ValueError(f"Oversized document part: {member}")
    return XML.fromstring(package.read(info), forbid_dtd=True)


def _relationships(package, part):
    base, name = posixpath.split(part)
    member = posixpath.join(base, "_rels", name + ".rels")
    if member not in package.NameToInfo:
        return {}
    result = {}
    for rel in _xml(package, member):
        if rel.get("TargetMode", "").lower() == "external":
            continue
        target = unquote(rel.get("Target", ""))
        if not target or ":" in target or "\\" in target:
            continue
        name = posixpath.normpath(posixpath.join(base, target)).lstrip("/")
        if not name.startswith("../") and name in package.NameToInfo:
            result[rel.get("Id")] = name
    return result


def _pictures(package, node, relations, address):
    seen = set()
    for image in _parts(node, "blip"):
        member = relations.get(_attr(image, "embed"))
        if member and member.lower().endswith(_IMAGE_EXT) and member not in seen:
            seen.add(member)
            yield _picture(package, member, address)


def _picture(package, member, address):
    from PIL import Image
    if package.getinfo(member).file_size > _MAX_XML:
        raise ValueError("Oversized embedded image")
    with Image.open(BytesIO(package.read(member))) as picture:
        image = rgb_image(picture)
    return Segment(location=dict(address, member=member, width=image.width, height=image.height),
                   image=image, origin="embedded")


def _word(package, pixels):
    name = "word/document.xml"
    document = _xml(package, name)
    rels = _relationships(package, name) if pixels else {}
    for index, paragraph in enumerate(_parts(document, "p"), 1):
        text = "".join((node.text or "") if _name(node.tag) == "t" else " "
                       for node in paragraph.iter() if _name(node.tag) in ("t", "tab", "br")).strip()
        location = {"type": "paragraph", "paragraph": index}
        if text:
            yield Segment(text, location, origin="document")
        if pixels:
            yield from _pictures(package, paragraph, rels, location)


def _slides(package, pixels):
    root = "ppt/presentation.xml"
    rels = _relationships(package, root)
    for i, slide in enumerate(_parts(_xml(package, root), "sldId"), 1):
        ref = next((v for k, v in slide.attrib.items() if k.endswith("}id")), None)
        if ref not in rels:
            raise ValueError(f"Missing slide {i}")
        name = rels[ref]
        node = _xml(package, name)
        text = "\n".join(t for p in _parts(node, "p") if (t := _text(p).strip()))
        location = {"type": "slide", "slide": i}
        if text:
            yield Segment(text, location, origin="slide")
        if pixels:
            yield from _pictures(package, node, _relationships(package, name), location)


def _sheets(package, pixels):
    root = "xl/workbook.xml"
    strings = []
    if "xl/sharedStrings.xml" in package.NameToInfo:
        strings = [_text(el) for el in _parts(_xml(package, "xl/sharedStrings.xml"), "si")]
    rels = _relationships(package, root)
    for sheet in _parts(_xml(package, root), "sheet"):
        name = rels.get(_attr(sheet, "id"))
        if not name:
            raise ValueError("Missing spreadsheet part")
        if "/chartsheets/" in name:
            continue
        sheet_name = sheet.get("name", "")
        data = _xml(package, name)
        for n, row in enumerate(_parts(data, "row"), 1):
            values = []
            for cell in _parts(row, "c"):
                kind = cell.get("t")
                nodes = {_name(child.tag): child for child in cell}
                value = (nodes["v"].text or "") if "v" in nodes else ""
                if kind == "s" and value:
                    key = int(value)
                    if not 0 <= key < len(strings):
                        raise ValueError("Invalid shared string index")
                    value = strings[key]
                elif kind == "inlineStr":
                    value = _text(cell)
                elif not value and "f" in nodes:
                    value = "=" + (nodes["f"].text or "")
                if value:
                    values.append(value)
            if values:
                yield Segment("\t".join(values), {"type": "row", "sheet": sheet_name,
                              "row": int(row.get("r", n))}, origin="table")
        if pixels:
            links = _relationships(package, name)
            for drawing in _parts(data, "drawing"):
                ref = links.get(_attr(drawing, "id"))
                if ref:
                    yield from _pictures(package, _xml(package, ref), _relationships(package, ref),
                                         {"type": "sheet", "sheet": sheet_name})


def _opendocument(package, ext, pixels):
    root = _xml(package, "content.xml")
    if ext == "ods":
        for sheet in _parts(root, "table"):
            n = 1
            for row in _parts(sheet, "table-row"):
                values = [" ".join(c.itertext()).strip() for c in row if _name(c.tag) == "table-cell"]
                if any(values):
                    yield Segment("\t".join(values), {"type": "row", "sheet": _attr(sheet, "name"),
                                  "row": n}, origin="table")
                n += int(_attr(row, "number-rows-repeated", "1"))
    else:
        for i, node in enumerate(_parts(root, "page" if ext == "odp" else "p"), 1):
            kind = "slide" if ext == "odp" else "paragraph"
            text = " ".join(node.itertext()).strip()
            if text:
                yield Segment(text, {"type": kind, kind: i}, origin="slide" if ext == "odp" else "document")
    if pixels:
        for member in package.namelist():
            if member.startswith("Pictures/") and member.lower().endswith(_IMAGE_EXT):
                yield _picture(package, member, {"type": "image"})


class _Chapter(_Content):
    def __init__(self):
        super().__init__()
        self.pictures = []

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        if not self.ignored and tag in ("img", "image", "svg:image"):
            fields = dict(attrs)
            ref = fields.get("src") or fields.get("href") or fields.get("xlink:href")
            if ref:
                self.pictures.append(ref)


def _inside(package, part, reference):
    # Resolve references in POSIX archive coordinates only, never on disk.
    path = unquote(reference.split("#", 1)[0].split("?", 1)[0])
    if not path or path.startswith("/") or ":" in path or "\\" in path:
        return None
    target = posixpath.normpath(posixpath.join(posixpath.dirname(part), path))
    if not target.startswith("../") and target in package.NameToInfo:
        return target
    return None


def _epub(package, pixels):
    container = _xml(package, "META-INF/container.xml")
    package_file = next((e.get("full-path") for e in _parts(container, "rootfile")
                         if e.get("full-path")), "")
    book = _inside(package, "", package_file)
    if not book:
        raise ValueError("EPUB package document is missing")
    metadata = _xml(package, book)
    manifest = {e.get("id"): _inside(package, book, e.get("href", ""))
                for e in _parts(metadata, "item") if e.get("id")}
    # Use the spine's reading order rather than archive or filename order.
    seen = set()
    rendered = set()
    for number, ref in enumerate(_parts(metadata, "itemref"), 1):
        name = manifest.get(ref.get("idref"))
        if not name:
            raise ValueError(f"Missing EPUB spine item {number}")
        if name in seen:
            continue
        seen.add(name)
        location = {"type": "chapter", "chapter": number, "chapter_file": name}
        if name.lower().endswith(_IMAGE_EXT):
            if pixels:
                yield _picture(package, name, location)
                rendered.add(name)
            continue
        if package.getinfo(name).file_size > _MAX_XML:
            raise ValueError("Oversized EPUB chapter")
        raw = package.read(name)
        parser = _Chapter()
        parser.feed(raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"))
        parser.close()
        text = "\n".join(p.strip() for p in "".join(parser.parts).splitlines() if p.strip())
        if text:
            yield Segment(text, location, origin="ebook")
        if pixels:
            chapter_images = set()
            for ref in parser.pictures:
                member = _inside(package, name, ref)
                if member and member.lower().endswith(_IMAGE_EXT) and member not in chapter_images:
                    yield _picture(package, member, location)
                    rendered.add(member)
                    chapter_images.add(member)
    if not seen:
        raise ValueError("EPUB has no reading order")
    if pixels:
        for member in manifest.values():
            if member and member.lower().endswith(_IMAGE_EXT) and member not in rendered:
                yield _picture(package, member, {"type": "image"})
                rendered.add(member)


def office(path, pixels):
    ext = path.suffix.lower().lstrip(".")
    with ZipFile(path) as package:
        entries = package.infolist()
        if len(entries) > _MAX_MEMBERS or sum(item.file_size for item in entries) > MAX_DOCUMENT_BYTES:
            raise ValueError("Document exceeds decompressed size or entry limit")
        if len(entries) != len(package.NameToInfo):
            raise ValueError("Duplicate parts in Office document")
        for item in entries:
            if re.search(r"(^|/)\.\.(/|$)", item.filename) or item.filename.startswith(("/", "\\")):
                raise ValueError("Invalid document part name")
            if item.flag_bits & 1:
                raise ValueError("Encrypted Office document")
        if ext == "docx":
            yield from _word(package, pixels)
        elif ext == "pptx":
            yield from _slides(package, pixels)
        elif ext == "xlsx":
            yield from _sheets(package, pixels)
        elif ext == "epub":
            yield from _epub(package, pixels)
        else:
            yield from _opendocument(package, ext, pixels)
