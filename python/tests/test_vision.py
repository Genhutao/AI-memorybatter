"""Offline visual integration checks. Only real model tests need prepared weights."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

from memorybatter import MediaDB, OCR, VisionEncoder, WhisperTranscriber
from memorybatter import prepare_vision, prepare_speech
from memorybatter.vision import FILES, rgb_image, vision_directory


def test_local_verification_never_creates_or_downloads_missing_models(tmp_path):
    folder = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="prepare_vision"):
        VisionEncoder(folder)
    assert prepare_vision.main(["--dir", str(folder), "--check"]) == 1
    assert prepare_speech.main(["--dir", str(folder), "--check"]) == 1
    assert not folder.exists()
    with pytest.raises(FileNotFoundError, match="prepare_speech"):
        WhisperTranscriber(model_dir=folder)._load()


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"threads": True}, {"cache_size": -1},
                                     {"passage_batch_size": 0}, {"passage_batch_size": True},
                                     {"passage_batch_size": 65}])
def test_model_settings_precede_disk_access(options):
    with pytest.raises(ValueError):
        VisionEncoder(**options)


def test_no_unverified_graph_before_model_import(tmp_path):
    (tmp_path / "tokenizer.json").write_bytes(bytes(FILES[0][1]))
    with pytest.raises(FileNotFoundError, match="invalid"):
        VisionEncoder(tmp_path)


def test_alpha_compositing_and_exif_orientation(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    transparent = Image.new("RGBA", (50, 20), (20, 0, 0, 0))
    assert rgb_image(transparent).getpixel((0, 0)) == (255, 255, 255)
    image = Image.new("RGB", (200, 100), "red")
    metadata = image.getexif()
    metadata[274] = 6
    path = tmp_path / "turned.jpg"
    image.save(path, exif=metadata)
    with MediaDB() as db:
        db.index_file(path)
        hit = db.search(image=path)["hits"][0]
        assert (hit["location"]["width"], hit["location"]["height"]) == (100, 200)
        assert hit["score"] == pytest.approx(1, abs=1e-5)
        preview = db.preview(hit)
        assert preview.size == (100, 200) and not preview.getexif()


@pytest.fixture(scope="module")
def vision():
    for module in ("PIL", "tokenizers", "numpy", "onnxruntime"):
        pytest.importorskip(module)
    if not all((vision_directory() / Path(source).name).is_file() for source, *_ in FILES):
        pytest.skip("Run python tools/prepare_vision.py for local model integration")
    return VisionEncoder(cache_size=4)


def test_clip_vector_normalization_cache_and_missing_inputs(vision):
    import numpy as np
    from PIL import Image
    vision.clear_cache()
    query = vision.encode_text("一只小猫")
    before = query.copy()
    query[0] += 1
    assert vision.encode_text("一只小猫") == before
    assert len(before) == 512 and np.linalg.norm(before) == pytest.approx(1, abs=1e-5)
    pic = Image.new("RGB", (128, 70), "red")
    vector = vision.encode_image(pic)
    assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)
    vector.clear()
    assert len(vision.encode_image(pic)) == 512
    assert vision.encode_images([]) == []
    for bad in ("", "   ", "x" * 16385):
        with pytest.raises(ValueError):
            vision.encode_text(bad)
    with pytest.raises(TypeError):
        vision.encode_images("file.png")
    vision.clear_cache()
    assert not vision._cache


def test_color_evidence_and_real_chinese_image_matching(tmp_path, vision):
    skimage = pytest.importorskip("skimage")
    from PIL import Image
    samples = Path(skimage.__file__).resolve().parent / "data"
    files = ("chelsea.png", "coffee.png", "rocket.jpg", "astronaut.png")
    if not all((samples / f).is_file() for f in files):
        pytest.skip("scikit-image sample files not bundled")
    path = tmp_path / "media"
    with MediaDB(path, vision=vision) as db:
        for i, name in enumerate(files):
            local = tmp_path / f"{i}.png"
            with Image.open(samples / name) as pic:
                pic.convert("RGB").save(local)
            db.index_file(local, source_id=str(i))
        for i, text in enumerate(("小猫", "一杯咖啡", "火箭发射", "宇航员")):
            result = db.search(text, channel="visual")
            assert result["hits"][0]["source"]["id"] == str(i)
        for color in ("red", "lime", "blue"):
            name = tmp_path / f"palette-{color}.png"
            Image.new("RGB", (128, 72), color).save(name)
            db.index_file(name, source_id=color, tags=["色卡"])
        hit = db.search("蓝色", channel="visual", filter={"all_tags": ["色卡"]})["hits"][0]
        assert hit["source"]["id"] == "blue"
        db.checkpoint()
    with MediaDB(path, vision=vision) as db:
        assert db.search(image=tmp_path / "1.png", limit=1)["hits"][0]["source"]["id"] == "1"
        assert db.stats()["visual"]["snapshot_loaded"]


def test_local_ocr_identifier_is_searchable(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("msyh.ttc" if sys.platform == "win32" else "DejaVuSans.ttf", 54)
    except OSError:
        pytest.skip("No suitable font for OCR fixture")
    shot = Image.new("RGB", (720, 164), "white")
    ImageDraw.Draw(shot).text((32, 26), "LT-2748", fill="black", font=font)
    path = tmp_path / "scan.png"
    shot.save(path)
    with MediaDB(ocr=OCR()) as db:
        db.index_file(path)
        result = db.search("2748", filter={"contains": ["2748"]})
        assert result["hits"][0]["location"]["origin"] == "ocr"
