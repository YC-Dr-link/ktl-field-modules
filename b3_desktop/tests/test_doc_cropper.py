from copy import deepcopy
from dataclasses import FrozenInstanceError, fields
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest

from b3_cropper import delete_preset, doc_cropper, inspect_crop_before_ai, list_presets, save_preset
from b3_cropper.contracts import (ApprovalCatalogEntry, CropError, IngestPageResult, LocalCrop,
                                  PreAICheckResult, SafeImage)
from b3_cropper.debug_viz import save_debug
from b3_cropper.doc_cropper import crop_document, detect_cells_for_editor
from conftest import (BOTTOM, BOTTOM_X, BOTTOM_Y, DATE, HEADER, KEYS, LABEL, PRIVATE,
                      ROWS, TOP, _grid, assert_clean_png, rgb)


def _match(pixels, color, tolerance=12):
    # Bounds use signed arithmetic. The tolerance also catches antialiased and JPEG pixels.
    color = np.array(color, dtype=int)
    return cv2.inRange(pixels, tuple(np.maximum(0, color-tolerance).tolist()),
                       tuple(np.minimum(255, color+tolerance).tolist()))


def _check_rows(page):
    assert page.warnings == ()
    assert tuple(c.field_key for c in page.local_crops) == KEYS
    assert page.serial_crop is page.local_crops[5]
    for index, crop in enumerate(page.local_crops):
        pixels = rgb(crop.png_bytes)
        h, w = pixels.shape[:2]
        own = _match(pixels, ROWS[index])
        assert cv2.countNonZero(own) > 500, crop.field_key
        assert own[h//2, w//2] != 0, crop.field_key
        for forbidden in (*ROWS[:index], *ROWS[index+1:], LABEL):
            assert cv2.countNonZero(_match(pixels, forbidden)) == 0, (crop.field_key, forbidden)


def _check_dates(page, digest):
    assert len(page.ai_crops) == 1
    safe, = page.ai_crops
    assert isinstance(safe, SafeImage)
    assert safe.tag == f"past_dates_p{page.page_index}" and safe.source_sha256 == digest
    assert_clean_png(safe.clean_png_bytes)
    pixels = rgb(safe.clean_png_bytes)
    assert cv2.countNonZero(_match(pixels, PRIVATE)) == 0
    assert cv2.countNonZero(_match(pixels, HEADER, tolerance=3)) == 0
    # Count eleven distinct orange bands; a crop that loses either end row must fail.
    marked_rows = np.flatnonzero((_match(pixels, DATE) != 0).mean(axis=1) > 0.4)
    bands = np.split(marked_rows, np.flatnonzero(np.diff(marked_rows) > 1) + 1)
    assert len(bands) == 11 and min(map(len, bands)) >= 5


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_7_rows_no_bleed(save_record):
    page, = crop_document(save_record())
    _check_rows(page)


def test_date_col_excludes_other_columns(save_record):
    path = save_record()
    page, = crop_document(path)
    _check_dates(page, _sha(path))


@pytest.mark.parametrize("dx,dy,angle,scale", list(itertools.product(
    (-.04, .04), (-.04, .04), (-1.2, 1.2), (.8, 1.3))))
def test_scanner_shift_and_skew_invariance(save_record, scan_variant, dx, dy, angle, scale):
    path = save_record(scan_variant(dx, dy, angle, scale))
    page, = crop_document(path)
    _check_rows(page)
    _check_dates(page, _sha(path))


@pytest.mark.parametrize("rotate", [Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                                    Image.Transpose.ROTATE_270])
def test_orientation_90_180_270_recovery(record, save_record, rotate):
    path = save_record(record.transpose(rotate))
    page, = crop_document(path)
    _check_rows(page)
    _check_dates(page, _sha(path))


@pytest.mark.parametrize("first_divider", [.148, .20])
def test_equal_height_orientation_and_date_column_snap(record, save_record, first_divider):
    sheet = record.copy()
    left, y, right, _ = BOTTOM
    width, height = right - left, TOP[3] - TOP[1]
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, y - 10, sheet.width, sheet.height), fill="white")
    xs, ys = _grid(draw, (left, y, right, y + height), (0, first_divider, *BOTTOM_X[2:]),
                   (0, *(.115 + i * .885 / 6 for i in range(7))))
    draw.rectangle((left + 12, ys[0] + 8, xs[1] - 8, ys[1] - 8), fill=HEADER)
    for y0, y1 in zip(ys[1:], ys[2:]):
        cy = (y0 + y1) // 2
        draw.rectangle((left + 20, cy - 6, xs[1] - 20, cy + 6), fill=DATE)
        draw.rectangle((xs[1] + round(.007 * width), cy - 6,
                        xs[1] + round(.027 * width), cy + 6), fill=PRIVATE)

    source = sheet.transpose(Image.Transpose.ROTATE_180)
    path = save_record(source)
    page, = crop_document(path)
    _check_rows(page)
    dates, = page.ai_crops
    assert dates.tag == "past_dates_p0"
    pixels = rgb(dates.clean_png_bytes)
    assert cv2.countNonZero(_match(pixels, PRIVATE)) == 0
    assert cv2.countNonZero(_match(pixels, HEADER, tolerance=3)) == 0
    marked = np.flatnonzero((_match(pixels, DATE) != 0).mean(axis=1) > .4)
    assert len(marked) > 0 and np.count_nonzero(np.diff(marked) > 1) == 5
    expected_right = min(.176, first_divider - .005)
    assert pixels.shape[1] == pytest.approx((expected_right - .008) * 1400, abs=3)

    # The debug outline must follow the snapped edge in original, upside-down pixels.
    outlines = []
    doc_cropper._crop_page(cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR), 0, _sha(path),
                           doc_cropper._doc_preset(None), outlines)
    quad, = [quad for key, _, quad in outlines if key == "past_dates"]
    assert quad[:, 0].min() == pytest.approx(source.width - 1 - (left + expected_right * width), abs=3)
    assert quad[:, 1].max() == pytest.approx(source.height - 1 - (y + .115 * height), abs=3)


def test_non_record_layout_rejected_before_cropping(save_record, doc_config, tmp_path):
    sheet = Image.new("RGB", (600, 850), "white")
    draw = ImageDraw.Draw(sheet)
    _grid(draw, (40, 80, 560, 280), (0, 1), (0, .5, 1))
    _grid(draw, (40, 400, 560, 720), (0, .5, 1), (0, .5, 1))
    path = save_record(sheet)
    page, = crop_document(path)
    assert page.warnings == ("TABLE_LAYOUT_MISMATCH",)
    assert page.local_crops == page.ai_crops == ()
    assert page.serial_crop is None

    doc_config.update(preset_id="synthetic_boxes", skip_layout_check=True)
    unchecked, = crop_document(path, save_preset(doc_config, tmp_path))
    assert unchecked.warnings == () and unchecked.local_crops and unchecked.ai_crops


def _crop_png(image):
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def test_pre_ai_content_passes(save_record):
    page, = crop_document(save_record())
    dates, = page.ai_crops
    assert inspect_crop_before_ai(dates.clean_png_bytes, kind="date_column") == PreAICheckResult("pass")
    field = np.full((48, 180, 3), 255, np.uint8)
    cv2.putText(field, "(1)", (18, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 2)
    assert inspect_crop_before_ai(bytearray(_crop_png(field))) == PreAICheckResult("pass")
    field[:] = 255
    cv2.rectangle(field, (20, 19), (160, 32), DATE[::-1], -1)
    assert inspect_crop_before_ai(_crop_png(field)) == PreAICheckResult("pass")


def test_pre_ai_blank_field_and_empty_grid():
    image = np.full((220, 96, 3), 255, np.uint8)
    blank = PreAICheckResult("blank", "EMPTY_CROP_CONTENT")
    assert inspect_crop_before_ai(_crop_png(image)) == blank
    for y in range(10, 210, 20):
        cv2.line(image, (0, y), (95, y), (0, 0, 0), 1, cv2.LINE_AA)
    image[15, 40] = 0
    assert inspect_crop_before_ai(_crop_png(image), kind="date_column") == blank


def test_pre_ai_stamp_precedes_divider_and_divider_depends_on_kind():
    image = np.full((100, 120, 3), 255, np.uint8)
    cv2.line(image, (60, 15), (60, 83), (0, 0, 0), 2)
    divider = PreAICheckResult("blocked", "INTERIOR_COLUMN_LINE")
    assert inspect_crop_before_ai(_crop_png(image), kind="date_column") == divider
    assert inspect_crop_before_ai(_crop_png(image)) == PreAICheckResult("pass")
    cv2.line(image, (60, 0), (60, 99), (0, 0, 0), 2)
    assert inspect_crop_before_ai(_crop_png(image)) == divider
    cv2.circle(image, (35, 35), 12, (35, 35, 210), -1)
    assert inspect_crop_before_ai(_crop_png(image)) == PreAICheckResult("blocked", "RED_STAMP_DETECTED")


@pytest.mark.parametrize("payload", [None, b"", b"synthetic invalid bytes", _crop_png(np.zeros((3, 8), np.uint8))])
def test_pre_ai_invalid_image(payload):
    assert inspect_crop_before_ai(payload) == PreAICheckResult("blocked", "INVALID_CROP_IMAGE")


def test_multipage_pdf_and_broken_page(pdf_record):
    before = _sha(pdf_record)
    pages = crop_document(pdf_record)
    assert [p.page_index for p in pages] == [0, 1, 2]
    for page in (pages[0], pages[2]):
        _check_rows(page)
        _check_dates(page, before)
    blank = pages[1]
    assert blank.warnings == ("TABLE_NOT_FOUND",)
    assert blank.serial_crop is None and blank.ai_crops == blank.local_crops == ()
    assert _sha(pdf_record) == before


def _assert_grid(cells, xs, ys):
    expected = [(x0, y0, x1, y1) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])]
    assert len(cells) == len(expected)
    np.testing.assert_allclose(cells, expected, rtol=0, atol=.007)


def test_custom_preset_override_and_route_switch(tmp_path, save_record):
    path = save_record()
    baseline, = crop_document(path)
    preset_file = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    config = json.loads(preset_file.read_text(encoding="utf-8"))
    config["tables"]["top"]["crops"][0].update(rel_box=[.58, .035, .70, .108], route="ai")
    override = tmp_path / "변경.json"
    override.write_text(json.dumps(config), encoding="utf-8")
    custom, = crop_document(path, override)
    assert [c.field_key for c in custom.local_crops] == list(KEYS[1:])
    assert [c.tag for c in custom.ai_crops] == ["maker_p0", "past_dates_p0"]
    moved = custom.ai_crops[0]
    assert isinstance(moved, SafeImage) and moved.source_sha256 == _sha(path)
    assert_clean_png(moved.clean_png_bytes)
    patch = rgb(moved.clean_png_bytes)
    original = rgb(baseline.local_crops[0].png_bytes)
    assert patch.shape[1] in (167, 168) and patch.shape[0] < original.shape[0]
    assert cv2.countNonZero(_match(patch, ROWS[0])) > 500
    assert tuple(custom.local_crops) == baseline.local_crops[1:]
    assert custom.ai_crops[1] == baseline.ai_crops[0]
    cells = detect_cells_for_editor(path, preset_path=override)
    _assert_grid(cells["top"], (0, .29, 1), [i/7 for i in range(8)])
    _assert_grid(cells["bottom"], BOTTOM_X, BOTTOM_Y)


def test_korean_path_and_speed_and_immutability(save_record):
    path = save_record(name="테스트_폴더/기록부_견본.png")
    before = _sha(path)
    crop_document(path)  # Warm imports/codec initialization outside the measurement.
    start = perf_counter()
    for _ in range(8):
        page, = crop_document(path)
    elapsed_ms = (perf_counter() - start) * 1000 / 8
    print(f"1240x1754 PNG, 8 full calls: {elapsed_ms:.1f} ms/image")
    assert elapsed_ms <= 200, elapsed_ms
    _check_rows(page)
    _check_dates(page, before)
    assert _sha(path) == before


def test_one_table_returns_no_crops(record, save_record):
    image = record.copy()
    image.paste("white", (0, 700, *image.size))
    path = save_record(image)
    page, = crop_document(path)
    assert page.warnings == ("TABLE_NOT_FOUND",)
    assert page.serial_crop is None and page.ai_crops == page.local_crops == ()
    assert detect_cells_for_editor(path) == {"top": [], "bottom": []}


def test_debug_cli_overlays_on_original_orientation(record, save_record, tmp_path):
    path = save_record(record.transpose(Image.Transpose.ROTATE_90), "누운_기록부.png")
    before = _sha(path)
    output = tmp_path / "크롭_확인"
    project_root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-m", "b3_cropper.debug_viz", str(path), str(output)],
                   env={**os.environ, "PYTHONPATH": str(project_root)}, check=True, capture_output=True)
    directory = output / "page_000"
    overlay = rgb((directory / "overlay.png").read_bytes())
    assert overlay.shape[:2] == (record.width, record.height)
    green = (30, 150, 30)
    left, top, right, bottom = TOP
    for fx, fy in ((.29, .012), (.992, .012), (.992, .136), (.29, .136)):
        x, y = round(left + fx*(right-left)), round(top + fy*(bottom-top))
        ox, oy = y, record.width-1-x
        assert cv2.countNonZero(_match(overlay[oy-7:oy+8, ox-7:ox+8], green)) > 0
    page, = crop_document(path)
    assert [p.read_bytes() for p in sorted((directory / "local").glob("*.png"))] == [
        c.png_bytes for c in page.local_crops]
    assert [p.read_bytes() for p in (directory / "ai").glob("*.png")] == [page.ai_crops[0].clean_png_bytes]
    assert _sha(path) == before


@pytest.fixture
def doc_config():
    path = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_editor_bar_ratio_splits_partial_vertical_divider(tmp_path, doc_config, save_record):
    table = np.full((200, 440, 3), 255, np.uint8)
    black = (0, 0, 0)
    cv2.rectangle(table, (0, 0), (439, 199), black, 3)
    cv2.line(table, (0, 100), (439, 100), black, 3)
    for start in (13, 116):
        cv2.line(table, (220, start), (220, start+69), black, 3)
    coarse = detect_cells_for_editor(table, table, v_bar_ratio=.55)
    fine = detect_cells_for_editor(table, table, v_bar_ratio=.25)
    assert detect_cells_for_editor(table, table) == coarse
    for name in ("top", "bottom"):
        _assert_grid(coarse[name], (0, 1), (0, .5, 1))
        _assert_grid(fine[name], (0, .5, 1), (0, .5, 1))

    # The same broken divider, transposed, must respond to the horizontal control.
    across = table.transpose(1, 0, 2)
    _assert_grid(detect_cells_for_editor(across, across, h_bar_ratio=.25)["top"],
                 (0, .5, 1), (0, .5, 1))
    _assert_grid(detect_cells_for_editor(across, across, h_bar_ratio=.55)["top"],
                 (0, .5, 1), (0, 1))
    for args in ({"h_bar_ratio": .01}, {"v_bar_ratio": 1.2}, {"h_bar_ratio": "0.5"},
                 {"v_bar_ratio": False}, {"h_bar_ratio": float("nan")}):
        with pytest.raises(CropError) as error:
            detect_cells_for_editor(tmp_path / "missing.png", **args)
        assert error.value.code == "INVALID_BAR_RATIO"

    # Exercise the same controls after real document rectification.
    sheet = Image.new("RGB", (540, 860), "white")
    top = Image.fromarray(table)
    sheet.paste(top, (50, 100))
    sheet.paste(top.resize((440, 330)), (50, 440))
    path = save_record(sheet)
    assert len(detect_cells_for_editor(path)["top"]) == 4
    assert len(detect_cells_for_editor(path, v_bar_ratio=.55)["top"]) == 2
    doc_config.pop("editor_bars")
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(doc_config), encoding="utf-8")
    assert len(detect_cells_for_editor(path, preset_path=legacy)["top"]) == 2
    assert len(detect_cells_for_editor(path, preset_path=legacy, v_bar_ratio=.25)["top"]) == 4


def test_preset_crud_lifecycle_and_builtin_protection(tmp_path, doc_config, save_record):
    user_dir = tmp_path / "사용자_서식"
    path = save_record()
    doc_config["preset_id"] = "my_form"
    assert list_presets(user_dir) == list_presets() == ["ktl_record_default"]
    target = save_preset(doc_config, user_dir)
    assert target == user_dir / "my_form.json"
    assert json.loads(target.read_text(encoding="utf-8")) == doc_config
    assert list_presets(user_dir) == ["ktl_record_default", "my_form"]
    original, = crop_document(path)
    assert crop_document(path, "ktl_record_default", user_dir=user_dir) == [original]
    assert crop_document(path, "my_form", user_dir=user_dir) == [original]

    box = [.58, .035, .70, .108]
    doc_config["tables"]["top"]["crops"][0]["rel_box"] = box
    assert save_preset(doc_config, user_dir) == target
    changed, = crop_document(path, "my_form", user_dir=user_dir)
    maker = changed.local_crops[0]
    assert maker.rel_box == tuple(box)
    patch = rgb(maker.png_bytes)
    assert patch.shape[1] in (167, 168) and cv2.countNonZero(_match(patch, ROWS[0])) > 500
    assert maker.png_bytes != original.local_crops[0].png_bytes
    assert changed.local_crops[1:] == original.local_crops[1:]

    previous = target.read_bytes()
    doc_config["tables"]["top"]["crops"][0]["rel_box"] = [.5, .2, .3, .8]
    for preset_id in ("my_form", "invalid_new"):
        doc_config["preset_id"] = preset_id
        with pytest.raises(CropError) as error:
            save_preset(doc_config, user_dir)
        assert error.value.code == "INVALID_PRESET"
    assert target.read_bytes() == previous and list(user_dir.iterdir()) == [target]
    delete_preset("my_form", user_dir)
    assert list_presets(user_dir) == ["ktl_record_default"]
    with pytest.raises(CropError) as error:
        delete_preset("my_form", user_dir)
    assert error.value.code == "PRESET_NOT_FOUND"

    unused = tmp_path / "not_created"
    for preset_id in ("ktl_record_default", "doc_ktl_record", "photo_mask", "PHOTO_MASK"):
        with pytest.raises(CropError) as save_err:
            save_preset({"preset_id": preset_id}, unused)
        with pytest.raises(CropError) as del_err:
            delete_preset(preset_id, unused)
        assert save_err.value.code == del_err.value.code == "PROTECTED_PRESET"
    assert not unused.exists()


def test_korean_preset_id_lifecycle(tmp_path, doc_config, save_record):
    preset_id = "시료채취_신규양식"
    doc_config["preset_id"] = preset_id
    doc_config["tables"]["top"]["crops"][0]["route"] = "skip"
    target = save_preset(doc_config, tmp_path)
    assert target == tmp_path / f"{preset_id}.json"
    assert list_presets(tmp_path) == ["ktl_record_default", preset_id]

    page, = crop_document(save_record(), preset_id, user_dir=tmp_path)
    assert tuple(c.field_key for c in page.local_crops) == KEYS[1:]

    delete_preset(preset_id, tmp_path)
    assert not target.exists()
    assert list_presets(tmp_path) == ["ktl_record_default"]


def test_preset_inventory_and_invalid_ids(tmp_path, doc_config):
    for preset_id in ("xyz", "abc"):
        doc_config["preset_id"] = preset_id
        save_preset(doc_config, tmp_path)
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "missing_tables.json").write_text('{"preset_id":"omitted"}', encoding="utf-8")
    assert list_presets(tmp_path) == ["ktl_record_default", "abc", "xyz"]
    before = set(tmp_path.iterdir())
    for bad_id in ("", "../escaped", "name.json", "a"*65, "공백 포함", "id\n"):
        doc_config["preset_id"] = bad_id
        with pytest.raises(CropError) as save_err:
            save_preset(doc_config, tmp_path)
        with pytest.raises(CropError) as del_err:
            delete_preset(bad_id, tmp_path)
        assert save_err.value.code == del_err.value.code == "INVALID_PRESET"
    assert set(tmp_path.iterdir()) == before


def test_atomic_replacement_failure_preserves_previous_preset(tmp_path, doc_config, monkeypatch):
    doc_config["preset_id"] = "atomic_test"
    target = save_preset(doc_config, tmp_path)
    previous = target.read_bytes()
    doc_config["tables"]["top"]["crops"][0]["route"] = "skip"

    def fail_replace(temp, destination):
        assert destination == target and temp.parent == target.parent
        assert json.loads(temp.read_text(encoding="utf-8")) == doc_config
        raise PermissionError("synthetic replacement failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises((PermissionError, CropError), match="synthetic replacement") as error:
        save_preset(doc_config, tmp_path)
    if isinstance(error.value, CropError):
        assert error.value.code == "PRESET_IO_ERROR"
        assert isinstance(error.value.__cause__, PermissionError)
    assert list(tmp_path.iterdir()) == [target] and target.read_bytes() == previous


def test_route_skip_and_custom_is_key(tmp_path, doc_config, save_record):
    source = save_record()
    doc_config["preset_id"] = "custom_key"
    top = doc_config["tables"]["top"]["crops"]
    top[0]["is_key"] = True
    top[5].update(route="skip", is_key=False, rel_box=[.5, .5, .50000001, .50000001])
    bottom = doc_config["tables"]["bottom"]["crops"]
    bottom[0]["route"] = "skip"
    config_path = save_preset(doc_config, tmp_path)
    bundle, = crop_document(source, config_path)
    assert [c.field_key for c in bundle.local_crops] == [k for k in KEYS if k != "serial_no"]
    assert bundle.ai_crops == ()
    assert bundle.serial_crop is bundle.local_crops[0] and bundle.serial_crop.field_key == "maker"

    # A skipped field (even a subpixel one) behaves exactly like a missing crop on the overlay.
    save_debug(source, tmp_path / "with_skips", config_path)
    stripped = deepcopy(doc_config)
    for table in stripped["tables"].values():
        table["crops"] = [c for c in table["crops"] if c["route"] != "skip"]
    save_debug(source, tmp_path / "without_skips", save_preset(stripped, tmp_path))
    debug = tmp_path / "with_skips" / "page_000"
    assert (debug / "overlay.png").read_bytes() == (
        tmp_path / "without_skips" / "page_000" / "overlay.png").read_bytes()
    assert len(list((debug / "local").glob("*.png"))) == 6
    assert list((debug / "ai").iterdir()) == []

    for route, is_key in (("local", True), ("ai", True), ("local", "true"), ("skip", True)):
        # With only one explicit key, its route restriction must still apply.
        top[0]["is_key"] = route == "local" and is_key is True
        bottom[0].update(route=route, is_key=is_key)
        with pytest.raises(CropError) as error:
            save_preset(doc_config, tmp_path)
        assert error.value.code == "INVALID_PRESET"


def test_legacy_serial_fallback_and_explicit_key_precedence(tmp_path, doc_config, save_record):
    source = save_record()
    crops = doc_config["tables"]["top"]["crops"]
    del crops[5]["is_key"]
    doc_config.pop("editor_bars")
    doc_config.pop("preset_id")
    legacy = tmp_path / "old_schema.json"

    def serial_crop():
        legacy.write_text(json.dumps(doc_config), encoding="utf-8")
        page, = crop_document(source, legacy)
        return page.serial_crop

    assert serial_crop().field_key == "serial_no"
    for index in (0, 6):  # The explicit key wins on either side of serial_no in iteration order.
        crops[index]["is_key"] = True
        assert serial_crop().field_key == KEYS[index]
        del crops[index]["is_key"]
    crops[5]["route"] = "skip"
    assert serial_crop() is None


def test_strip_prefix_suffix_passthrough_and_validation(tmp_path, doc_config, save_record):
    source = save_record()
    default, = crop_document(source)
    assert {c.field_key: (c.strip_prefix, c.strip_suffix) for c in default.local_crops} == {
        key: ("제", "호") if key == "approval_no" else ("", "") for key in KEYS
    }

    doc_config["preset_id"] = "strip_form"
    crops = doc_config["tables"]["top"]["crops"]
    approval = next(c for c in crops if c["key"] == "approval_no")
    approval.update(strip_prefix="No.", strip_suffix="원")
    user_dir = tmp_path / "사용자"
    file = save_preset(doc_config, user_dir)
    custom, = crop_document(source, "strip_form", user_dir=user_dir)
    original = next(c for c in default.local_crops if c.field_key == "approval_no")
    changed = next(c for c in custom.local_crops if c.field_key == "approval_no")
    assert changed == LocalCrop("approval_no", original.png_bytes, original.rel_box, "No.", "원")

    # Saving and reading a hand-edited file must enforce the same rule, even for skipped fields.
    saved = file.read_bytes()
    for route, option, value in (
        ("local", "strip_prefix", 123), ("local", "strip_suffix", None),
        ("ai", "strip_prefix", "제"), ("ai", "strip_suffix", "호"),
        ("skip", "strip_prefix", " "), ("skip", "strip_suffix", "원"),
    ):
        approval.update(route=route, strip_prefix="", strip_suffix="")
        approval[option] = value
        with pytest.raises(CropError) as failed_save:
            save_preset(doc_config, user_dir)
        assert failed_save.value.code == "INVALID_PRESET"
        assert file.read_bytes() == saved and list(user_dir.iterdir()) == [file]
        invalid = tmp_path / "수동_편집.json"
        invalid.write_text(json.dumps(doc_config, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(CropError) as failed_load:
            crop_document(source, invalid)
        assert failed_load.value.code == "INVALID_PRESET"


def test_optional_strip_fields_on_legacy_and_nonlocal_routes(tmp_path, doc_config, save_record):
    source = save_record()
    doc_config.pop("editor_bars")
    doc_config["preset_id"] = "legacy_form"
    top = doc_config["tables"]["top"]["crops"]
    approval = next(c for c in top if c["key"] == "approval_no")
    del approval["strip_prefix"], approval["strip_suffix"]
    preset = save_preset(doc_config, tmp_path)
    legacy, = crop_document(source, preset)
    assert all((c.strip_prefix, c.strip_suffix) == ("", "") for c in legacy.local_crops)
    serial = legacy.serial_crop
    assert serial == LocalCrop(serial.field_key, serial.png_bytes, serial.rel_box)

    # Empty options are legal on both nonlocal routes; preserve whitespace on a local key.
    approval.update(route="skip", strip_prefix="", strip_suffix="")
    doc_config["tables"]["bottom"]["crops"][0].update(strip_prefix="", strip_suffix="")
    key = next(c for c in top if c.get("is_key"))
    key["strip_prefix"] = " No. "
    scoped, = crop_document(source, save_preset(doc_config, tmp_path))
    assert (scoped.serial_crop.strip_prefix, scoped.serial_crop.strip_suffix) == (" No. ", "")
    assert "approval_no" not in [c.field_key for c in scoped.local_crops]
    assert scoped.ai_crops == legacy.ai_crops


def test_catalog_candidates_and_legacy_warning_argument():
    entry = ApprovalCatalogEntry("SYNTH-APP", "2000-01-01", None, "SYNTH-MODEL",
                                 "SYNTH-DEVICE", "SYNTH-IMPORT", "SYNTH-MAKER", "generic")
    assert tuple(f.name for f in fields(ApprovalCatalogEntry)) == (
        "approval_no", "approval_date", "first_approval_date", "model_code",
        "device_name", "importer", "manufacturer", "inferred_category",
    )
    with pytest.raises(FrozenInstanceError):
        entry.model_code = "SYNTH-OTHER"

    base = (0, None, "needs_check", None)
    warnings = ("SYNTH_WARNING",)
    assert IngestPageResult(*base).catalog_candidates == ()
    old = IngestPageResult(*base, warnings)
    assert old == IngestPageResult(*base, warnings=warnings)
    assert old.catalog_candidates == () and old.warnings == warnings
    new = IngestPageResult(*base, (entry,), warnings)
    assert new == IngestPageResult(*base, catalog_candidates=(entry,), warnings=warnings)
    assert new.catalog_candidates == (entry,) and new.warnings == warnings
