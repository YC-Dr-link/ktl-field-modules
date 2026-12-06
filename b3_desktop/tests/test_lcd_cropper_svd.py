"""Synthetic pixel and contract checks for the Stage 2/3 boundary."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import replace
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from b3_cropper import (
    DefaultStage2CpuProcessor, compose_e1_tile_sheets, extract_lcd_panel,
    render_color_svd_diag_png, slice_template_chunks,
)
from b3_cropper.contracts import CropError, FieldChunk, SafeImage, Stage1Result, TemplateFieldSpec, TemplateSpec
from conftest import assert_clean_png, rgb


FULL = (0.0, 0.0, 1.0, 1.0)
STAGE1 = Stage1Result(7, "synthetic", lcd_box_ltrb=FULL)
SLATE = (50, 54, 62)
PAD = (244, 245, 247)


def photo(pixels):
    stream = BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text("comment", "Synthetic metadata to discard")
    Image.fromarray(pixels).save(stream, format="PNG", pnginfo=info, dpi=(150, 150))
    data = stream.getvalue()
    return SafeImage("synthetic", data, hashlib.sha256(data).hexdigest())


def band_image(bg, ink, height=88, width=100):
    pixels = np.full((height, width, 3), bg, np.uint8)
    for start, end, strength in ((0.55, 0.70, 0.36), (0.70, 0.85, 0.68), (0.85, 1.0, 1.0)):
        color = np.rint(np.array(bg) * (1 - strength) + np.array(ink) * strength)
        pixels[:, round(start * width):round(end * width)] = color
    return pixels


@pytest.mark.parametrize("first", ["b3_cropper", "b3_cropper.contracts"])
def test_contracts_and_package_load_without_imaging_libraries(first):
    code = f"""
import sys
import {first}
import b3_cropper.contracts
import b3_cropper
heavy = {{'cv2', 'numpy', 'PIL', 'pypdfium2'}}
assert heavy.isdisjoint(sys.modules), heavy.intersection(sys.modules)
from b3_cropper import DefaultStage2CpuProcessor
assert 'cv2' in sys.modules and 'pypdfium2' not in sys.modules
"""
    root = str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": root}, check=True)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_cw_rotation_of_tight_roi(angle):
    pixels = np.arange(16 * 32 * 3, dtype=np.uint16).astype(np.uint8).reshape(16, 32, 3)
    stage = replace(STAGE1, rot_cw=angle, lcd_box_ltrb=(0.25, 0.25, 0.75, 0.75))
    data, source = DefaultStage2CpuProcessor().extract_lcd_panel(photo(pixels), stage)
    assert source == "fallback_vlm_rect"
    np.testing.assert_array_equal(rgb(data), np.rot90(pixels[4:12, 8:24], -(angle // 90)))
    assert_clean_png(data)


@pytest.mark.parametrize(("mode", "bg", "panel", "source"), [
    ("mono_lcd", (15, 15, 15), (170, 192, 165), "quad_otsu"),
    ("mono_lcd", (250, 250, 250), (20, 20, 215), "quad_sat"),
    ("mono_lcd", (255, 255, 0), (0, 0, 255), "quad_lab_b"),
    ("tft_inner_white", (10, 45, 140), (237, 239, 244), "quad_inner_white"),
])
def test_selective_perspective_warp_preserves_corner_order(mode, bg, panel, source):
    pixels = np.full((160, 240, 3), bg, np.uint8)
    corners = np.float32([(27, 27), (213, 20), (219, 139), (20, 133)])
    cv2.fillConvexPoly(pixels, corners.astype(np.int32), panel)
    unit = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
    transform = cv2.getPerspectiveTransform(unit, corners)
    marks = np.float32([(.15, .15), (.85, .15), (.85, .85), (.15, .85)])
    colors = [(20, 0, 0), (0, 70, 0), (0, 0, 80), (65, 60, 55)]
    centers = cv2.perspectiveTransform(marks[None], transform)[0]
    for center, color in zip(centers, colors):
        cv2.circle(pixels, tuple(np.rint(center).astype(int)), 6, color, -1)
    data, actual_source = extract_lcd_panel(photo(pixels), STAGE1, panel_mode=mode, canon_wh=(75, 50))
    assert actual_source == source
    flat = rgb(data)
    assert flat.shape == (100, 150, 3)
    for (x, y), color in zip(marks, colors):
        assert tuple(flat[round(y * 99), round(x * 149)]) == color
    assert_clean_png(data)

    template = TemplateSpec("dev", panel_mode=mode, canon_w=75, canon_h=50, fields=(
        TemplateFieldSpec("left", "Left", (0, 0, .5, 1)),
    ))
    chunk, = slice_template_chunks(photo(pixels), STAGE1, template)
    assert chunk.flat_source == source
    expected = cv2.resize(flat[:, :75], (66, 88), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(rgb(chunk.chunk_png_bytes), expected)


def test_padded_search_sees_bezel_outside_tight_box():
    pixels = np.zeros((160, 256, 3), np.uint8)
    pixels[40:120, 32:224] = (195, 208, 182)
    stage = replace(STAGE1, lcd_box_ltrb=(.125, .25, .875, .75))
    data, source = extract_lcd_panel(photo(pixels), stage)
    assert source == "quad_otsu"
    assert rgb(data).shape == (80, 192, 3)


@pytest.mark.parametrize("shape", ["ellipse", "off_center", "two_panels", "saturated_tft", "solid"])
def test_ambiguous_quad_falls_back_to_tight_pixels(shape):
    pixels = np.full((120, 200, 3), 16, np.uint8)
    if shape == "ellipse":
        cv2.ellipse(pixels, (100, 60), (84, 51), 0, 0, 360, (220,) * 3, -1)
    elif shape == "off_center":
        pixels[4:116, 4:95] = 220
    elif shape == "two_panels":
        pixels[20:100, 10:85] = pixels[20:100, 115:190] = 220
    elif shape == "saturated_tft":
        pixels[15:105, 20:180] = (255, 255, 0)
    mode = "tft_inner_white" if shape == "saturated_tft" else "mono_lcd"
    data, source = extract_lcd_panel(photo(pixels), STAGE1, panel_mode=mode, canon_wh=(60, 40))
    assert source == "fallback_vlm_rect"
    np.testing.assert_array_equal(rgb(data), cv2.resize(pixels, (120, 80), interpolation=cv2.INTER_CUBIC))


@pytest.mark.parametrize("changes", [
    {"rot_cw": 45}, {"lcd_box_ltrb": None}, {"lcd_box_ltrb": (0, 0, 0, 1)},
    {"lcd_box_ltrb": (0, -0.01, 1, 1)}, {"lcd_box_ltrb": (0, 0, float("nan"), 1)},
    {"lcd_box_ltrb": (0, 1, 1)}, {"lcd_box_ltrb": (0, 0, 1.01, 1)},
])
def test_invalid_stage1_geometry_before_decode(changes):
    with pytest.raises(CropError) as error:
        extract_lcd_panel(SafeImage("bad", b"", ""), replace(STAGE1, **changes))
    assert error.value.code == "INVALID_STAGE1_GEOMETRY"


@pytest.mark.parametrize("data", [b"", b"invalid"])
def test_decode_errors(data):
    with pytest.raises(CropError) as error:
        extract_lcd_panel(SafeImage("bad", data, ""), STAGE1)
    assert error.value.code == "DECODE_FAILED"
    with pytest.raises(CropError) as error:
        render_color_svd_diag_png(data)
    assert error.value.code == "DECODE_FAILED"


@pytest.mark.parametrize("size", [(1, 20), (20, 0), (50.5, 20)])
def test_invalid_canonical_dimensions(size):
    with pytest.raises(CropError) as error:
        extract_lcd_panel(SafeImage("bad", b"", ""), STAGE1, canon_wh=size)
    assert error.value.code == "INVALID_CANON_SIZE"


@pytest.mark.parametrize("crop_h", [44, 88, 176])
def test_field_geometry_and_ghost_tones(crop_h):
    width = crop_h * 10
    strip = band_image((215, 215, 215), (40, 40, 40), crop_h, width)
    strip[:crop_h // 2, :width // 4] = (46, 115, 138)
    pixels = np.concatenate([np.full_like(strip, 205), strip], axis=0)
    image = photo(pixels)
    template = TemplateSpec("dev", canon_w=width // 2, canon_h=crop_h, revision=3, fields=(
        TemplateFieldSpec("number", "Number", (0, .5, 1, 1)),
        TemplateFieldSpec("dot", "Dot", (0, 0, 1e-8, 1e-8)),
    ))
    number, dot = DefaultStage2CpuProcessor().slice_chunks(image, STAGE1, template)
    assert (number.chunk_id, dot.chunk_id) == ("p007_r3_number", "p007_r3_dot")
    assert (number.photo_index, number.template_key, number.template_revision, number.field_key) == (
        7, "dev", 3, "number",
    )
    assert (number.source_sha256, number.lcd_box_ltrb, number.rot_cw, number.flat_source) == (
        image.source_sha256, FULL, 0, "fallback_vlm_rect",
    )
    interpolation = cv2.INTER_AREA if crop_h > 88 else cv2.INTER_CUBIC
    expected = cv2.resize(strip, (880, 88), interpolation=interpolation)
    np.testing.assert_array_equal(rgb(number.chunk_png_bytes), expected)
    assert rgb(dot.chunk_png_bytes).shape == (88, 88, 3)
    assert_clean_png(number.chunk_png_bytes)
    assert_clean_png(dot.chunk_png_bytes)


def test_invalid_field_box_and_empty_template():
    image = photo(np.zeros((4, 4, 3), np.uint8))
    template = TemplateSpec("dev", canon_w=2, canon_h=2)
    assert slice_template_chunks(image, STAGE1, template) == ()
    field = TemplateFieldSpec("bad", "Bad", (0, .6, 1, .4))
    with pytest.raises(CropError) as error:
        slice_template_chunks(image, STAGE1, replace(template, fields=(field,)))
    assert error.value.code == "INVALID_FIELD_BOX"


@pytest.mark.parametrize(("h", "w"), [(100, 400), (17, 62)])
def test_fallback_fields_use_rotated_native_tight_roi(h, w):
    native = band_image((10, 40, 120), (40, 80, 200), h, w)
    pixels = np.pad(np.rot90(native), ((w, w), (h, h), (0, 0)))
    stage = replace(STAGE1, rot_cw=90, lcd_box_ltrb=(1 / 3, 1 / 3, 2 / 3, 2 / 3))
    template = TemplateSpec("dev", panel_mode="tft_inner_white", canon_w=100, canon_h=100,
                            fields=(TemplateFieldSpec("full", "Full", FULL),
                                    TemplateFieldSpec("right", "Right", (.5, 0, 1, 1))))
    chunks = slice_template_chunks(photo(pixels), stage, template)
    panel = native
    if h < 88:
        panel = cv2.resize(native, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
    for chunk, crop in zip(chunks, (panel, panel[:, panel.shape[1] // 2:]), strict=True):
        assert chunk.flat_source == "fallback_vlm_rect"
        width = round(88 * crop.shape[1] / crop.shape[0])
        interpolation = cv2.INTER_AREA if crop.shape[0] > 88 else cv2.INTER_CUBIC
        expected = cv2.resize(crop, (width, 88), interpolation=interpolation)
        np.testing.assert_array_equal(rgb(chunk.chunk_png_bytes), expected)


@pytest.mark.parametrize("width", [4096, 4097])
def test_field_chunk_width_limit(width):
    image = photo(np.zeros((88, width, 3), np.uint8))
    template = TemplateSpec("dev", fields=(TemplateFieldSpec("wide", "Wide", FULL),))
    if width == 4096:
        chunk, = slice_template_chunks(image, STAGE1, template)
        assert rgb(chunk.chunk_png_bytes).shape == (88, width, 3)
    else:
        with pytest.raises(CropError, match="Field wide aspect ratio produces excessive width 4097px") as error:
            slice_template_chunks(image, STAGE1, template)
        assert error.value.code == "OVERSIZED_FIELD_CHUNK"


def test_thin_field_rejected_before_resize(monkeypatch):
    image = photo(np.zeros((88, 1024, 3), np.uint8))
    template = TemplateSpec("dev", fields=(TemplateFieldSpec("strip", "Strip", (0, 0, 1, .125)),))
    resize = cv2.resize

    def check_resize(image, size, **kwargs):
        assert size != (8192, 88), "oversized allocation attempted"
        return resize(image, size, **kwargs)

    monkeypatch.setattr(cv2, "resize", check_resize)
    with pytest.raises(CropError, match="Field strip aspect ratio produces excessive width 8192px") as error:
        slice_template_chunks(image, STAGE1, template)
    assert error.value.code == "OVERSIZED_FIELD_CHUNK"


@pytest.mark.parametrize(("bg", "ink"), [
    ((200, 219, 191), (20, 28, 19)), ((4, 48, 8), (70, 244, 88)),
    ((4, 20, 90), (200, 231, 255)), ((0, 0, 0), (220, 221, 224)),
])
def test_svd_four_exact_bands_for_both_polarities(bg, ink):
    data = render_color_svd_diag_png(photo(band_image(bg, ink)).clean_png_bytes)
    assert_clean_png(data)
    result = rgb(data)
    for left, right, color in [(0, 55, (255, 255, 255)), (55, 70, (255, 115, 20)),
                               (70, 85, (185, 35, 210)), (85, 100, (15, 25, 65))]:
        assert np.all(result[:, left:right] == color)


@pytest.mark.parametrize("size", [(1, 1), (88, 100)])
def test_constant_color_maps_to_white(size):
    data = photo(np.full((*size, 3), (15, 90, 155), np.uint8)).clean_png_bytes
    with np.errstate(all="raise"):
        assert np.all(rgb(render_color_svd_diag_png(data)) == 255)


def make_chunks(count):
    chunks = []
    for i in range(count):
        h, w = (44, 30) if i == 1 else (88, 100)
        pixels = band_image((205, 220, 209), (4 + i, 12, 25), h, w)
        image = photo(pixels)
        chunks.append(FieldChunk(f"chunk{i}", i, "dev", 1, "field", image.clean_png_bytes,
                                 image.source_sha256, FULL, 0))
    return chunks


@pytest.mark.parametrize(("count", "limit", "batch_sizes"), [
    (9, 9, [9]), (11, 9, [9, 2]), (18, 18, [18]), (19, 18, [18, 1]),
])
def test_sheet_batches_and_mapping(count, limit, batch_sizes):
    chunks = make_chunks(count)
    sheets = compose_e1_tile_sheets(chunks, max_slots_per_sheet=limit)
    assert len(sheets) == len(batch_sizes)
    for i, (sheet, n) in enumerate(zip(sheets, batch_sizes)):
        assert sheet.sheet_id == f"e1_sheet_{i + 1:02d}"
        expected = tuple((f"R{j // 3 + 1}C{j % 3 + 1}", chunks[i * limit + j].chunk_id)
                         for j in range(n))
        assert sheet.slot_to_chunk_id == expected
        assert_clean_png(sheet.sheet_png_bytes)
        assert rgb(sheet.sheet_png_bytes).shape == (
            14 + ((n + 2) // 3) * (208 + 14), 14 + min(3, n) * (120 + 14), 3,
        )


def test_sheet_walls_borders_header_native_patches_and_trailing_empty_cell():
    chunks = make_chunks(8)
    sheet, = compose_e1_tile_sheets(chunks)
    image = rgb(sheet.sheet_png_bytes)
    for index in range(4):
        assert np.all(image[:, index * 134:index * 134 + 14] == SLATE)
        assert np.all(image[index * 222:index * 222 + 14] == SLATE)
    assert np.all(image[458:458 + 208, 282:282 + 120] == SLATE)
    assert "R3C3" not in dict(sheet.slot_to_chunk_id)
    for i, chunk in enumerate(chunks):
        row, col = divmod(i, 3)
        x, y = 14 + col * 134, 14 + row * 222
        cell = image[y:y + 208, x:x + 120]
        assert np.all(cell[[0, -1]] == 0) and np.all(cell[:, [0, -1]] == 0)
        assert np.all(cell[[1, -2], 1:-1] == 255) and np.all(cell[1:-1, [1, -2]] == 255)
        header = cell[2:24, 2:-2]
        assert np.any(np.all(header == 255, axis=2)) and np.any(np.all(header == SLATE, axis=2))
        patch = rgb(chunk.chunk_png_bytes)
        if patch.shape[0] == 44:
            patch = cv2.resize(patch, (60, 88), interpolation=cv2.INTER_CUBIC)
        left = (120 - patch.shape[1]) // 2
        right = left + patch.shape[1]
        np.testing.assert_array_equal(cell[24:112, left:right], patch)
        assert np.all(cell[24:-2, 2:left] == PAD) and np.all(cell[24:-2, right:-2] == PAD)
        assert np.all(cell[112:118, 2:-2] == PAD)
        diag = render_color_svd_diag_png(photo(patch).clean_png_bytes)
        np.testing.assert_array_equal(cell[118:206, left:right], rgb(diag))


def test_custom_columns_and_empty_input():
    assert compose_e1_tile_sheets([]) == ()
    sheet, = compose_e1_tile_sheets(make_chunks(3), cols=2)
    assert [slot for slot, _ in sheet.slot_to_chunk_id] == ["R1C1", "R1C2", "R2C1"]


@pytest.mark.parametrize("width", [1500, 4096])
def test_wide_sheets_fit_pixel_budget_and_preserve_native_patches(width):
    chunks = make_chunks(4)
    for i, chunk in enumerate(chunks):
        patch = band_image((105 + i, 130, 155), (15, 25, 35), width=width)
        chunks[i] = replace(chunk, chunk_png_bytes=photo(patch).clean_png_bytes)
    sheets = compose_e1_tile_sheets(chunks, max_slots_per_sheet=3)
    mapped = []
    for sheet in sheets:
        canvas = rgb(sheet.sheet_png_bytes)
        assert canvas.shape[1] <= 4096
        assert 1 <= len(sheet.slot_to_chunk_id) <= 3
        for label, chunk_id in sheet.slot_to_chunk_id:
            row, col = map(int, label[1:].split("C"))
            patch = rgb(chunks[len(mapped)].chunk_png_bytes)
            y = 14 + (row - 1) * 222 + 24
            x = np.flatnonzero(np.all(canvas[y] == patch[0, 0], axis=1))[0]
            assert x >= (col - 1) * width
            np.testing.assert_array_equal(canvas[y:y + 88, x:x + width], patch)
            mapped.append(chunk_id)
    assert mapped == [chunk.chunk_id for chunk in chunks]


@pytest.mark.parametrize(("height", "width"), [(88, 4097), (176, 4097), (44, 2049)])
def test_sheet_rejects_excessive_decoded_or_resized_width(height, width):
    chunk, = make_chunks(1)
    data = photo(np.zeros((height, width, 3), np.uint8)).clean_png_bytes
    with pytest.raises(CropError) as error:
        compose_e1_tile_sheets([replace(chunk, chunk_png_bytes=data)])
    assert error.value.code == "OVERSIZED_FIELD_CHUNK"


@pytest.mark.parametrize(("limit", "cols"), [(0, 3), (19, 3), (9, 0), (2.5, 3), (9, -1)])
def test_invalid_sheet_config_even_with_empty_input(limit, cols):
    with pytest.raises(CropError) as error:
        compose_e1_tile_sheets([], max_slots_per_sheet=limit, cols=cols)
    assert error.value.code == "INVALID_TILE_CONFIG"
