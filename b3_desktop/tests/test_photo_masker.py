from datetime import datetime
import hashlib
from io import BytesIO
import json
import os

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from b3_cropper.contracts import CropError
from b3_cropper.photo_masker import mask_photos
from conftest import assert_clean_png, rgb


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reselecting_photos_preserves_indexed_names_and_hashes(make_photo):
    early = make_photo("20260609_090000.jpg")
    late = make_photo("20260609_100000.jpg", size=(510, 320))
    expected = [(p.name, _sha(p)) for p in (early, late)]
    for selection in ((late, early), (early, late)):
        batch = mask_photos(selection)
        assert list(batch.sha256_by_name.items()) == expected
        assert [s.source_sha256 for s in batch.screens] == list(batch.sha256_by_name.values())


def test_chronological_sort_and_exam_date(make_photo):
    late, early, middle = paths = [make_photo(name) for name in
        ("20260609_180708.jpg", "20260609_172916.jpg", "20260609_173209.jpg")]
    # Give the identically sized photos distinct pixels, so hash ordering is observable.
    make_photo(late.name, size=(490, 320))
    make_photo(middle.name, size=(510, 320))
    before = {p.name: _sha(p) for p in paths}
    batch = mask_photos(paths)
    assert batch.photo_first == "20260609172916"
    assert batch.inferred_exam_date == "2026-06-09"
    assert [s.tag for s in batch.screens] == ["screen_00", "screen_01", "screen_02"]
    assert [s.source_sha256 for s in batch.screens] == [_sha(p) for p in (early, middle, late)]
    assert batch.sha256_by_name == before == {p.name: _sha(p) for p in paths}


@pytest.mark.parametrize("size", [(500, 300), (300, 500), (500, 500)])
def test_watermark_blackout_landscape_and_portrait(make_photo, size):
    path = make_photo("20260609_172916.jpg", size=size)
    source = rgb(path.read_bytes())
    item, = mask_photos([path]).screens
    assert_clean_png(item.clean_png_bytes)
    result = rgb(item.clean_png_bytes)
    w, h = size
    x = w * (48 if w >= h else 65) // 100
    y = h * (84 if w >= h else 88) // 100
    assert (source[y:, :x] == (255, 255, 255)).all(axis=2).any()
    assert result[y:, :x].max() == 0
    expected = source.copy()
    expected[y:, :x] = 0
    np.testing.assert_array_equal(result, expected)


def test_exif_completely_stripped_and_source_untouched(make_photo):
    path = make_photo("측정_견본.jpg", metadata=True, stamp="2026:06:09 17:29:16")
    before = _sha(path)
    tokens = [b"SYNTH-ARTIST", b"SYNTH-DESCRIPTION", b"SYNTH-GPS", b"SYNTH-ICC", b"SYNTH-COMMENT"]
    source = path.read_bytes()
    assert all(token in source for token in tokens)
    with Image.open(BytesIO(source)) as original:
        exif = original.getexif()
        assert exif[315] == "SYNTH-ARTIST" and exif[270] == "SYNTH-DESCRIPTION"
        assert exif.get_ifd(0x8825)[27].endswith(b"SYNTH-GPS")
    batch = mask_photos([path])
    item, = batch.screens
    assert_clean_png(item.clean_png_bytes)
    assert all(token not in item.clean_png_bytes for token in tokens)
    assert batch.photo_first == "20260609172916"
    assert _sha(path) == item.source_sha256 == batch.sha256_by_name[path.name] == before


def test_exif_filename_mtime_priority_and_ties(make_photo):
    a = make_photo("a_20260610-153045.jpg", stamp="2026:06:09 13:02:03")
    b = make_photo("b_20260608_080000.jpg", stamp="2026:06:09 13:02:03")
    c = make_photo("c_20260609130400.jpg", stamp="invalid time")
    d = make_photo("d_20261399-285060.jpg")
    dt = datetime(2026, 6, 9, 13, 3, 0)
    for p in (a, b, c, d):
        os.utime(p, (dt.timestamp(), dt.timestamp()))
    # Distinct EXIF/bytes allow the exact name-based tie order to be checked.
    make_photo(b.name, size=(481, 320), stamp="2026:06:09 13:02:03")
    os.utime(b, (dt.timestamp(), dt.timestamp()))
    batch = mask_photos([c, d, b, a])
    assert batch.photo_first == "20260609130203"
    assert [s.source_sha256 for s in batch.screens] == [_sha(p) for p in (a, b, d, c)]
    assert mask_photos([d]).photo_first == "20260609130300"
    assert mask_photos([c]).photo_first == "20260609130400"
    hyphen = make_photo("20260610-153045.jpg")
    assert mask_photos([hyphen]).photo_first == "20260610153045"


def test_exif_orientation_before_portrait_mask(make_photo):
    path = make_photo("oriented.jpg", size=(500, 300), orientation=6)
    before = np.rot90(rgb(path.read_bytes()), k=-1).copy()  # Orientation 6 rotates clockwise.
    before[440:, :195] = 0
    item, = mask_photos([path]).screens
    np.testing.assert_array_equal(rgb(item.clean_png_bytes), before)
    assert_clean_png(item.clean_png_bytes)


def test_text_chunks_removed_and_custom_mask(tmp_path):
    path = tmp_path / "메타_20260609_172916.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "SYNTH-TEXT")
    info.add_itxt("Note", "SYNTH-ITXT")
    Image.new("RGB", (101, 51), "white").save(path, pnginfo=info)
    cfg = tmp_path / "마스크.json"
    cfg.write_text(json.dumps({name: {"rel_mask": [.1, .5, .3, .9]}
                               for name in ("landscape", "portrait")}), encoding="utf-8")
    before = _sha(path)
    item, = mask_photos([path], cfg).screens
    expected = np.full((51, 101, 3), 255, np.uint8)
    expected[25:46, 10:31] = 0
    np.testing.assert_array_equal(rgb(item.clean_png_bytes), expected)
    assert_clean_png(item.clean_png_bytes)
    assert _sha(path) == before


def test_empty_batch_and_ambiguous_source_names(make_photo):
    with pytest.raises(CropError) as empty:
        mask_photos([])
    assert empty.value.code == "EMPTY_BATCH"
    paths = [make_photo("one/same.jpg"), make_photo("two/same.jpg")]
    with pytest.raises(CropError) as ambiguous:
        mask_photos(paths)
    assert ambiguous.value.code == "DUPLICATE_NAME"
