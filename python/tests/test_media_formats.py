"""Real on-disk format fixtures. Files and generated previews live in pytest temporary directories."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import os
import subprocess
import wave
import zipfile

import pytest

from memorybatter import MediaDB

ROOT = Path(__file__).resolve().parents[2]


def _pic(path, color="blue", size=(192, 128)):
    Image = pytest.importorskip("PIL.Image")
    Image.new("RGB", size, color).save(path)
    return path


def _movie(path, subtitles=None):
    av = pytest.importorskip("av")
    Image = pytest.importorskip("PIL.Image")
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4", rate=4)
        stream.width, stream.height = 160, 96
        stream.pix_fmt = "yuv420p"
        if subtitles is not None:
            with av.open(str(subtitles), format="srt") as source:
                track = output.add_stream_from_template(source.streams.subtitles[0])
                for packet in source.demux(source.streams.subtitles[0]):
                    if packet.dts is not None:
                        packet.stream = track
                        output.mux(packet)
        for color in ("red", "lime", "blue"):
            for _ in range(4):
                frame = av.VideoFrame.from_image(Image.new("RGB", (160, 96), color))
                for packet in stream.encode(frame):
                    output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def test_embedded_chinese_subtitles_track_and_timed_visual_search(tmp_path):
    sidecar = tmp_path / "input.srt"
    sidecar.write_text("1\n00:00:00,500 --> 00:00:01,900\n项目编号 <i>PX-80</i>\n正在验收\n\n"
                       "2\n00:00:02,000 --> 00:00:02,980\n下一幕\n", encoding="utf8")
    path = _movie(tmp_path / "inband.mkv", sidecar)
    with MediaDB() as db:
        info = db.index_file(path, subtitle_track=0, align_captions=True)
        assert info["images"] == 3 and info["parts"] == 5
        assert db.index_file(path, subtitle_track=0, align_captions=True)["unchanged"]
        hit = db.search("绿色", channel="visual", filter={"contains": ["PX-80"]})["hits"][0]
        assert hit["text"] == "项目编号 PX-80\n正在验收"
        assert hit["location"]["start_ms"] == 1000 and hit["location"]["subtitle_track"] == 0
        assert db.preview(hit).getpixel((0, 0))[1] > 228
        cue = db.search("PX-80", filter={"attrs": {"mb.type": "cue"}})["hits"][0]["location"]
        assert (cue["start_ms"], cue["end_ms"]) == (500, 1900)
        with pytest.raises(ValueError, match="track"):
            db.index_file(path, subtitle_track=2, batch_size=1)
        assert db.stats()["parts"] == 5
        with pytest.raises(ValueError, match="sidecar"):
            db.index_file(path, subtitle_track=0, subtitles=sidecar)
    with MediaDB(vision=None) as db:
        assert db.index_file(path, subtitle_track=0)["parts"] == 2
        assert db.search("下一幕")["hits"][0]["location"]["start_ms"] == 2000


def test_video_scene_cuts_video_time_range_and_preview(tmp_path):
    path = _movie(tmp_path / "clip.mp4")
    with MediaDB() as db:
        result = db.index_file(path, every_ms=5000, scene_threshold=0.2)
        assert result["parts"] == 3
        hit = db.search("蓝色", channel="visual", kind="video")["hits"][0]
        assert hit["location"]["start_ms"] == 2000
        assert hit["location"]["scene_cut"] and hit["location"]["frame"] == 8
        assert db.preview(hit).getpixel((0, 0))[2] > 230
        selected = db.search(start_ms=1000, until_ms=2000)
        assert len(selected["hits"]) == 1
        assert selected["hits"][0]["location"]["frame"] == 4
        with pytest.raises(ValueError, match="max_frames"):
            db.index_file(path, every_ms=300, max_frames=2, batch_size=1)
        assert db.stats()["parts"] == 3
        assert db.index_file(path, every_ms=5000, scene_threshold=None)["parts"] == 1
        with pytest.raises(ValueError, match="stale"):
            db.preview(hit)


def test_video_and_audio_use_the_same_clock_when_video_starts_late(tmp_path):
    av = pytest.importorskip("av")
    Image = pytest.importorskip("PIL.Image")
    from fractions import Fraction
    from memorybatter.speech import _windows
    path = tmp_path / "delay.mkv"
    with av.open(str(path), "w") as output:
        video = output.add_stream("mpeg4", rate=4)
        video.width, video.height = 160, 96
        video.pix_fmt = "yuv420p"
        audio = output.add_stream("pcm_s16le", rate=16000)
        audio.layout = "mono"
        for i in range(8):
            sound = av.AudioFrame(format="s16", layout="mono", samples=4000)
            sound.sample_rate = 16000
            sound.pts, sound.time_base = i * 4000, Fraction(1, 16000)
            sound.planes[0].update(bytes(sound.planes[0].buffer_size))
            for packet in audio.encode(sound):
                output.mux(packet)
            if i >= 4:
                frame = av.VideoFrame.from_image(Image.new("RGB", (160, 96), "blue"))
                frame.pts, frame.time_base = i, Fraction(1, 4)
                for packet in video.encode(frame):
                    output.mux(packet)
        for stream in (audio, video):
            for packet in stream.encode():
                output.mux(packet)
    assert next(_windows(path, 30))[0] == 0
    sidecar = tmp_path / "delay.vtt"
    sidecar.write_text("WEBVTT\n\n00:01.000 --> 00:01.500\n同步台词\n", encoding="utf8")
    with MediaDB() as db:
        db.index_file(path, subtitles=sidecar, align_captions=True)
        result = db.search("蓝色", channel="visual", filter={"contains": ["同步台词"]})
        assert result["hits"][0]["location"]["start_ms"] == 1000
        assert result["hits"][0]["location"]["frame"] == 0


def test_captions_and_ocr_join_the_right_frames_without_losing_cues(tmp_path):
    path = _movie(tmp_path / "clip.mp4")
    sidecar = tmp_path / "clip.srt"
    sidecar.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n项目编号 XZ-97\n\n"
        "2\n00:00:00,990 --> 00:00:02,100\n正在验收\n\n"
        "3\n00:00:00,200 --> 00:00:00,500\n短字幕\n", encoding="utf8")

    class FakeOCR:
        model_id = "sample-ocr"

        def recognize(self, picture):
            return "屏幕编号 Z-30"

    with MediaDB(ocr=FakeOCR()) as db:
        args = dict(subtitles=sidecar, every_ms=1000, scene_threshold=None, clues=["复核"])
        db.index_file(path, **args)
        conditions = {"contains": ["XZ-97", "正在验收", "Z-30"], "all_clues": ["复核"]}
        assert not db.search("绿色", channel="visual", filter=conditions)["hits"]
        indexed = db.index_file(path, align_captions=True, **args)
        assert not indexed["unchanged"] and indexed["parts"] == 6 and indexed["images"] == 3
        assert db.index_file(path, align_captions=True, **args)["unchanged"]
        result = db.search("绿色", channel="visual", filter=conditions)
        assert len(result["hits"]) == 1
        hit = result["hits"][0]
        assert hit["location"]["caption_origin"] == "subtitle"
        assert hit["location"]["caption_count"] == 2 and hit["location"]["start_ms"] == 1000
        assert hit["location"]["origin"] == "ocr" and "屏幕编号" in hit["text"]
        assert db.preview(hit).getpixel((0, 0))[1] > 228
        assert not db.search("蓝色", channel="visual", start_ms=2000, filter=conditions)["hits"]
        assert db.search("短字幕", filter={"contains": ["短字幕"]})["hits"][0]["location"]["start_ms"] == 200
        assert db.search("正在验收", filter={"attrs": {"mb.type": "cue"}})["hits"][0]["location"]["cue"] == 2


def test_voice_alignment_and_subtitle_priority(tmp_path):
    path = _movie(tmp_path / "talk.mp4")

    class Voice:
        model_id = "sample-voice"
        calls = 0

        def transcribe(self, source):
            self.calls += 1
            yield {"start_ms": 1800, "end_ms": 2100, "text": "转写内容"}

    voice = Voice()
    with MediaDB(transcriber=voice) as db:
        db.index_file(path, align_captions=True)
        hit = db.search("蓝色", channel="visual", filter={"contains": ["转写内容"]})["hits"][0]
        assert hit["location"]["caption_origin"] == "speech"
        assert hit["location"]["start_ms"] == 2000
        subtitles = tmp_path / "talk.srt"
        subtitles.write_text("1\n00:00:00,030 --> 00:00:01,200\n已校对字幕\n", encoding="utf8")
        db.index_file(path, subtitles=subtitles, align_captions=True)
        assert voice.calls == 1
        assert not db.search(filter={"contains": ["转写内容"]})["hits"]
        assert db.search("绿色", channel="visual", filter={"contains": ["已校对字幕"]})["hits"]


def test_pdf_page_text_scan_and_previews(tmp_path):
    pytest.importorskip("pypdfium2")
    pdf = pytest.importorskip("pypdf")
    pytest.importorskip("PIL")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    path = tmp_path / "pages.pdf"
    writer = pdf.PdfWriter()
    for text in ("alpha", "unique-bravo"):
        page = writer.add_blank_page(width=320, height=180)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F 22 Tf 20 80 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    with MediaDB() as db:
        manifest = db.index_file(path)
        assert manifest["images"] == 2
        hit = db.search("unique-bravo")["hits"][0]
        assert hit["location"]["page"] == 2
        assert db.preview(hit, max_side=180).width == 180
        assert not db.search("unique-bravo", filter={"ranges": {"mb.page": {"lt": 2}},
                                            "contains": ["bravo"]})["hits"]
        report = db.write_html(db.search("unique-bravo"), tmp_path / "result.html").read_text("utf8")
        assert "#page=2" in report and "data:image/jpeg;base64," in report


def _chinese_cid_pdf(path):
    pdf = pytest.importorskip("pypdf")
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, NameObject,
                               NumberObject, TextStringObject)

    def fields(**values):
        return DictionaryObject({NameObject("/" + k): v for k, v in values.items()})

    writer = pdf.PdfWriter()
    info = fields(Registry=TextStringObject("Adobe"), Ordering=TextStringObject("GB1"), Supplement=NumberObject(5))
    child = fields(Type=NameObject("/Font"), Subtype=NameObject("/CIDFontType0"),
                   BaseFont=NameObject("/Heiti"), CIDSystemInfo=info)
    font = fields(Type=NameObject("/Font"), Subtype=NameObject("/Type0"), BaseFont=NameObject("/Heiti"),
                  Encoding=NameObject("/UniGB-UTF16-H"), DescendantFonts=ArrayObject([writer._add_object(child)]))
    reference = writer._add_object(font)
    for text in ("测试", "月球表面有许多大小不同的环形山。"):
        page = writer.add_blank_page(width=560, height=130)
        page[NameObject("/Resources")] = fields(Font=fields(F=reference))
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F 25 Tf 24 72 Td <{text.encode('utf-16-be').hex()}> Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    return path


@pytest.mark.parametrize("vision", ["pixels", None])
def test_chinese_pdf_with_predefined_unicode_cmap_preserves_text_and_page(tmp_path, vision):
    pytest.importorskip("pypdfium2")
    pytest.importorskip("PIL")
    path = _chinese_cid_pdf(tmp_path / "cid.pdf")
    with MediaDB(vision=vision) as db:
        assert db.index_file(path)["images"] == (2 if vision else 0)
        assert db.index_file(path)["unchanged"]
        assert db.search(filter={"contains": ["测试"]})["hits"][0]["text"] == "测试"
        result = db.search(filter={"contains": ["环形山"]})["hits"]
        assert len(result) == 1 and result[0]["location"]["page"] == 2
        assert result[0]["text"] == "月球表面有许多大小不同的环形山。"


def test_pdf_corrupt_text_uses_optional_ocr_without_replacing_a_readable_page(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    pytest.importorskip("PIL")
    pdf = pytest.importorskip("pypdf")
    from memorybatter import _extract
    path = _chinese_cid_pdf(tmp_path / "bad.pdf")
    invalid = "\x03错\x04乱码\ufffd"
    useful = "长篇报告里有一个缺失的字形。" * 15 + "\ufffd"
    pages = iter((invalid, useful))
    monkeypatch.setattr(pdf.PageObject, "extract_text", lambda self: next(pages))
    monkeypatch.setattr(_extract, "_pdfium_text", lambda view: invalid)

    class Reader:
        model_id = "test-ocr"
        def recognize(self, image):
            return "识别的第一段"

    with MediaDB(ocr=Reader()) as db:
        db.index_file(path)
        hits = {h["location"]["page"]: h for h in db.search()["hits"]}
        assert hits[1]["text"] == "识别的第一段" and hits[1]["location"]["origin"] == "ocr"
        assert hits[2]["text"] == useful and hits[2]["location"]["origin"] == "pdf"


def test_docx_paragraph_and_embedded_picture(tmp_path):
    pytest.importorskip("defusedxml")
    docx = pytest.importorskip("docx")
    file = tmp_path / "第十组.docx"
    doc = docx.Document()
    doc.add_paragraph("项目上线")
    doc.add_paragraph("验收编号 LT-4812")
    doc.add_picture(str(_pic(tmp_path / "ref.png")))
    doc.save(file)
    with MediaDB() as db:
        manifest = db.index_file(file)
        assert manifest["images"] == 1 and manifest["parts"] == 3
        assert db.search("LT-4812")["hits"][0]["location"]["paragraph"] == 2
        item = db.search("蓝色", channel="visual")["hits"][0]
        assert item["location"]["paragraph"] == 3
        assert (item["location"]["width"], item["location"]["height"]) == (192, 128)
        assert item["location"]["member"].startswith("word/media/")
        assert db.preview(item).getpixel((0, 0)) == (0, 0, 255)


def test_xlsx_row_sheet_and_formula_are_preserved(tmp_path):
    pytest.importorskip("defusedxml")
    xlsx = pytest.importorskip("openpyxl")
    file = tmp_path / "cost.xlsx"
    workbook = xlsx.Workbook()
    workbook.active.title = "费用"
    workbook.active["A1"] = "首行"
    workbook.active["A18"] = "年度预算"
    workbook.active["B18"] = 24000
    workbook.active["C18"] = "=B18/12"
    workbook.save(file)
    with MediaDB() as db:
        db.index_file(file)
        hit = db.search("年度预算", filter={"ranges": {"mb.row": {"gte": 10}}})["hits"][0]
        assert hit["location"]["sheet"] == "费用" and hit["location"]["row"] == 18
        assert "24000" in hit["text"] and "=B18/12" in hit["text"]


def test_presentation_order_and_embedded_picture(tmp_path):
    pytest.importorskip("defusedxml")
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches
    path = tmp_path / "show.pptx"
    deck = pptx.Presentation()
    for title in ("出差申请", "方案评审"):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = title
    slide.shapes.add_picture(str(_pic(tmp_path / "sample.jpg", "red")), Inches(1), Inches(3))
    order = deck.slides._sldIdLst
    order.insert(0, order[-1])
    deck.save(path)
    with MediaDB() as db:
        db.index_file(path)
        assert db.search("方案评审")["hits"][0]["location"]["slide"] == 1
        img = db.search("红色", channel="visual")["hits"][0]
        assert img["location"]["slide"] == 1 and db.preview(img).getpixel((0, 0))[0] > 245


@pytest.mark.parametrize("ext,unit,piece", [
    ("odt", "paragraph", "<text:p>星空观察</text:p>"),
    ("odp", "slide", "<draw:page><text:p>星空观察</text:p></draw:page>"),
    ("ods", "row", "<table:table table:name='观测'><table:table-row>"
     "<table:table-cell><text:p>星空观察</text:p></table:table-cell></table:table-row></table:table>"),
])
def test_opendocument(tmp_path, ext, unit, piece):
    pytest.importorskip("defusedxml")
    file = tmp_path / ("content." + ext)
    with zipfile.ZipFile(file, "w") as z:
        z.writestr("content.xml", "<r xmlns:text='t' xmlns:draw='d' xmlns:table='a'>" + piece + "</r>")
    with MediaDB() as db:
        db.index_file(file)
        assert db.search("星空")["hits"][0]["location"][unit] == 1


def test_heic_photo_ingest_reference_and_preview(tmp_path):
    plugin = pytest.importorskip("pillow_heif")
    from PIL import Image
    photo = tmp_path / "手机照片.heic"
    plugin.from_pillow(Image.new("RGB", (96, 72), "blue")).save(photo, quality=87)
    with MediaDB() as db:
        db.index_file(photo)
        hit = db.search(image=photo, extension="heic")["hits"][0]
        assert hit["location"]["width"] == 96 and hit["score"] == pytest.approx(1, abs=1e-5)
        assert db.preview(hit).getpixel((10, 10))[2] > 245


def test_epub_spine_chapter_image_and_local_only_references(tmp_path):
    pytest.importorskip("defusedxml")
    image = _pic(tmp_path / "cover.png", "lime")
    path = tmp_path / "reader.epub"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<container xmlns="e"><rootfiles>'
                   '<rootfile full-path="OPS/book.opf"/></rootfiles></container>')
        z.writestr("OPS/book.opf", '<package xmlns="p"><manifest>'
                   '<item id="a" href="text/a.xhtml"/><item id="b" href="text/b.xhtml"/>'
                   '<item id="photo" href="img/ch%20two.png"/></manifest>'
                   '<spine><itemref idref="b"/><itemref idref="a"/></spine></package>')
        z.writestr("OPS/text/a.xhtml", '<html><body><p>第二章 北极光</p>'
                   '<img src="../img/ch%20two.png#picture" alt="插画"/>'
                   '<img src="https://example.invalid/absent.png"/>'
                   '<img src="../../../cover.png"/><script>隐藏脚本</script></body></html>')
        z.writestr("OPS/text/b.xhtml", "<html><body><p>第一章 夜空</p></body></html>")
        z.write(image, "OPS/img/ch two.png")
    with MediaDB() as db:
        info = db.index_file(path)
        assert info["images"] == 1 and info["parts"] == 3
        first = db.search("夜空", kind="ebook")["hits"][0]
        assert first["location"]["chapter"] == 1 and db.preview(first) is None
        assert db.search("北极光")["hits"][0]["location"]["chapter"] == 2
        assert not db.search(filter={"contains": ["隐藏脚本"]})["hits"]
        pic = db.search("绿色", channel="visual", filter={"ranges": {"mb.chapter": {"gte": 2}}})["hits"][0]
        assert pic["location"]["chapter_file"] == "OPS/text/a.xhtml"
        assert db.preview(pic).getpixel((0, 0)) == (0, 255, 0)
        assert "第 2 章" in db.write_html(db.search(), tmp_path / "book.html").read_text("utf8")


def test_animated_image_and_tiff(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    imgs = [Image.new("RGB", (50, 40), color) for color in ("red", "lime", "blue")]
    first = tmp_path / "sequence.gif"
    second = tmp_path / "multi.tiff"
    imgs[0].save(first, save_all=True, append_images=imgs[1:], duration=[300, 500, 100])
    imgs[0].save(second, save_all=True, append_images=imgs[1:])
    with MediaDB() as db:
        db.index_file(first)
        db.index_file(second)
        hit = db.search("蓝色", channel="visual", extension="gif")["hits"][0]
        assert hit["location"]["start_ms"] == 800 and hit["location"]["end_ms"] == 900
        assert db.preview(hit).getpixel((0, 0)) == (0, 0, 255)
        page = db.search("绿色", extension="tiff")["hits"][0]
        assert page["location"]["page"] == 2 and db.preview(page).getpixel((0, 0)) == (0, 255, 0)


def test_invalid_docx_members_and_entities_are_never_opened(tmp_path):
    pytest.importorskip("defusedxml")
    from defusedxml.common import DTDForbidden
    path = tmp_path / "bad.docx"
    with MediaDB() as db:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("../escape", "bad")
        with pytest.raises(ValueError, match="Invalid document part"):
            db.index_file(path)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("word/document.xml", '<!DOCTYPE foo [<!ENTITY v "text">]><p>&v;</p>')
        with pytest.raises(DTDForbidden):
            db.index_file(path)
        assert db.stats()["files"] == 0 and not (tmp_path / "escape").exists()


def test_transcript_speech_adapter_and_silent_audio(tmp_path):
    pytest.importorskip("av")
    from memorybatter.speech import WhisperTranscriber, _windows
    p = tmp_path / "audio.wav"
    with wave.open(str(p), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(bytes(16000))
    assert sum(len(row) for _, row in _windows(p, 30)) == pytest.approx(16000, abs=2)
    assert list(WhisperTranscriber(model_dir=tmp_path).transcribe(p)) == []

    class Adapter:
        model_id = "adapter-1"
        def transcribe(self, path):
            yield {"text": "讲话内容", "start_ms": 5, "end_ms": 880}

    caption = tmp_path / "caption.vtt"
    caption.write_text("WEBVTT\n\n00:00.000 --> 00:00.880\n<i>优先字幕</i>\n", encoding="utf8")
    with MediaDB(transcriber=Adapter()) as db:
        db.index_file(p)
        assert db.search("讲话")["hits"][0]["location"]["origin"] == "speech"
        db.index_file(p, subtitles=caption)
        assert db.search("字幕")["hits"][0]["location"]["origin"] == "subtitle"
        assert not db.search(filter={"contains": ["讲话"]})["hits"]


def test_report_escapes_text_and_checks_original_hash(tmp_path):
    source = _pic(tmp_path / "plain.png")
    note = tmp_path / "memo.txt"
    note.write_text("<script>alert('test')</script>", encoding="utf8")
    target = tmp_path / "result.html"
    with MediaDB() as db:
        db.index_file(source)
        db.index_file(note)
        output = db.search()
        db.write_html(output, target, title="<script>alert(1)</script>")
        data = target.read_text("utf8")
        assert "<script>" not in data and "&lt;script&gt;" in data and "data:image/jpeg;base64," in data
        with pytest.raises(FileExistsError):
            db.write_html(output, target)
        hit = next(h for h in output["hits"] if h["source"]["kind"] == "image")
        _pic(source, "red")
        with pytest.raises(ValueError, match="changed"):
            db.preview(hit)
        hit["source"]["path"] = str(note)
        with pytest.raises(ValueError, match="path"):
            db.preview(hit)


def test_cli_model_free_ingestion_and_search(tmp_path):
    pic = _pic(tmp_path / "sample.jpg")
    def call(*args):
        result = subprocess.run([sys.executable, "-m", "memorybatter", "media", "--db", tmp_path / "db",
                                 *args], env=dict(os.environ, PYTHONPATH=str(ROOT / "python")),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert result.returncode == 0, result.stderr.decode("utf8", "replace")
        return json.loads(result.stdout)["result"]
    assert call("ingest", pic, "--clue", "行程", "--checkpoint")["images"] == 1
    assert call("search", "蓝色", "--require-clue", "行程")["hits"][0]["source"]["name"] == "sample.jpg"
    assert call("search", "--image", pic, "--channel", "visual")["hits"][0]["score"] > .999
    assert call("stats")["files"] == 1
