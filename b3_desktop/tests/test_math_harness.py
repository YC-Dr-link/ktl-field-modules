"""Offline checks for native LCD diagnostics, local vetoes and review priority."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from b3_controller.draft import dump_draft, restore_draft
from b3_cropper import lcd_processor, svd_tile
from b3_cropper.contracts import GateVerdict, TemplateFieldSpec, TemplateSpec
from b3_device_db import SQLiteDeviceRepository
from b3_vision_ai import AdapterStage3QualityGate, HarnessPolicy
from conftest import rgb
from test_lcd_cropper_svd import FULL, STAGE1, photo
from test_lcd_pipeline_e2e import SERIAL, Transports, make_controller, screen, slots


FIELD = TemplateFieldSpec("value", "Main digits", FULL)
TEMPLATE = TemplateSpec("panel", fields=(FIELD,))


@pytest.fixture
def slice_field(monkeypatch):
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: None)

    def extract(pixels):
        chunk, = lcd_processor.slice_template_chunks(photo(pixels), STAGE1, TEMPLATE)
        return chunk

    return extract


@pytest.mark.parametrize("background", [180, 255])
def test_glare_does_not_hide_ink_or_hatch_white_tft(background, slice_field):
    patch = np.full((88, 120, 3), background, np.uint8)
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.putText(mask, "42", (45, 65), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 4)
    ink = mask > 127
    patch[ink] = 20
    patch[12:42, 8:36] = 255
    diag = svd_tile.color_svd_diag_bgr(patch)
    expected = np.full_like(patch, 255)
    expected[ink] = (65, 25, 15)
    if background < 245:
        y, x = np.nonzero(patch[:, :, 0] == 255)
        expected[y, x] = 0
        yellow = (x + y) % 6 < 3
        expected[y[yellow], x[yellow]] = (0, 215, 255)
    np.testing.assert_array_equal(diag, expected)
    chunk = slice_field(patch)
    for data in (chunk.diag_png_bytes, svd_tile.render_color_svd_diag_png(chunk.chunk_png_bytes)):
        np.testing.assert_array_equal(rgb(data), expected[:, :, ::-1])


@pytest.mark.parametrize(("saturated_columns", "hatch"), [(39, True), (40, False), (41, False)])
def test_white_fraction_is_measured_inside_modal_five_bit_bin(saturated_columns, hatch):
    patch = np.full((88, 120, 3), 242, np.uint8)
    patch[:, :saturated_columns] = 246  # Same 5-bit bin as 242.
    patch[:, 80:] = 30
    colors = svd_tile.color_svd_diag_bgr(patch)
    assert bool((colors == (0, 215, 255)).all(axis=2).any()) is hatch


def test_single_glare_pixel_survives_native_pooling(slice_field):
    native = np.full((176, 240, 3), 180, np.uint8)
    native[45, 49] = 255
    result = rgb(slice_field(native).diag_png_bytes)
    assert tuple(result[22, 24]) == (0, 0, 0)
    assert np.count_nonzero((result != 255).any(axis=2)) == 1


@pytest.mark.parametrize("keep_sparse", [False, True])
def test_one_lsb_background_is_white(keep_sparse):
    noise = np.random.default_rng(0).integers(-1, 2, (10000, 3))
    grades = svd_tile.ink_grades((160 + noise).astype(np.uint8), keep_sparse=keep_sparse)
    assert not np.any(grades)


@pytest.mark.parametrize("ink", [20, 230])
@pytest.mark.parametrize("count", [1, 10, 99])
def test_sparse_decimal_has_correct_polarity_on_noisy_background(ink, count):
    noise = np.random.default_rng(0).integers(-1, 2, (10000, 3))
    pixels = (160 + noise).astype(np.uint8)
    pixels[:count] = ink
    grades = svd_tile.ink_grades(pixels, keep_sparse=True)
    assert np.all(grades[:count] == 3)
    assert np.all(grades[count:] == 0)


def test_four_normal_bands_survive_one_lsb_noise():
    levels = np.repeat([220, 148, 84, 20], [7000, 1000, 1000, 1000])
    noise = np.random.default_rng(0).integers(-1, 2, (len(levels), 3))
    pixels = (levels[:, None] + noise).astype(np.uint8)
    expected = np.repeat([0, 1, 2, 3], [7000, 1000, 1000, 1000])
    for keep_sparse in (True, False):
        np.testing.assert_array_equal(svd_tile.ink_grades(pixels, keep_sparse=keep_sparse), expected)


def test_horizontal_only_compression_pools_native_centers():
    native = np.full((88, 240, 3), 180, np.uint8)
    native[40, 41] = 20
    native[40, 45] = 255
    panel = lcd_processor._Panel(native, "fallback_vlm_rect", native, np.eye(3))
    aligned = lcd_processor._field_diagnostic(panel, (0, 0, 240, 88), (120, 88))
    assert np.isnan(aligned.u[40, 22])
    expected = np.zeros((88, 120), np.uint8)
    expected[40, 20] = 3
    np.testing.assert_array_equal(aligned.grades(), expected)


def test_brighter_unsaturated_background_stays_white():
    patch = np.full((88, 120, 3), 150, np.uint8)
    patch[:, :22] = 210
    patch[:, 80:99] = 20
    patch[5:17, 100:] = 255
    colors = svd_tile.color_svd_diag_bgr(patch)
    assert (colors[:, :22] == 255).all()
    assert (colors[:, 80:99] == (65, 25, 15)).all()


def bars(sigma=0):
    patch = np.full((88, 180, 3), 195, np.uint8)
    for x in (50, 84, 118):
        patch[14:74, x:x + 15] = 20
    return cv2.GaussianBlur(patch, (0, 0), sigma) if sigma else patch


@pytest.mark.parametrize("horizontal", [False, True])
def test_sharp_and_blurred_strokes(horizontal, slice_field):
    for sigma, veto in ((0, False), (0.8, False), (2.8, True)):
        patch = bars(sigma)
        if horizontal:
            patch = np.rot90(patch[:, 45:133]).copy()
        assert slice_field(patch).blur_veto is veto


def test_edge_support_count_polarity_and_saturation():
    # One linear eight-pixel edge per row. The center contains 11 or 12 rows.
    profile = np.clip((np.arange(80, dtype=np.float32) - 35) / 8, 0, 1)
    u = np.tile(profile, (24, 1))
    assert not svd_tile.blur_veto(u[:22])
    assert svd_tile.blur_veto(u)
    u[::2] = 1 - profile
    assert not svd_tile.blur_veto(u)
    u[:] = profile
    u[:, 34] = np.nan  # Adjacent to the first observed gradient.
    assert not svd_tile.blur_veto(u)
    u[:] = profile * 0.17
    assert not svd_tile.blur_veto(u)


@pytest.mark.parametrize("weights", [
    [0.3, 0.1, 0.2, 0.1, 0.3],  # W10..90 = 4.33, sigma = 1.61
    [0.92] + [0.0] * 9 + [0.08],  # W10..90 < 1, sigma = 2.71
])
def test_either_physical_width_can_veto(weights):
    profile = np.r_[np.zeros(35), np.cumsum(weights), np.ones(40)]
    assert svd_tile.blur_veto(np.tile(profile, (24, 1)))


def test_all_blurred_slots_skip_transport_including_legacy_chunk(slice_field):
    blurred = slice_field(bars(2.8))
    legacy = replace(blurred, chunk_id="legacy", diag_png_bytes=None, blur_veto=False)
    sheet, = svd_tile.compose_e1_tile_sheets([blurred, legacy])
    assert sheet.blur_veto_slots == ("R1C1", "R1C2")
    transport = Mock()
    verdicts = AdapterStage3QualityGate(transport).evaluate_sheets([sheet])
    transport.assert_not_called()
    assert verdicts == {key: GateVerdict(key, "FAIL", "blur_smear", "fail_blur_smear")
                        for key in (blurred.chunk_id, legacy.chunk_id)}


@pytest.mark.parametrize("error", [False, True])
def test_partial_veto_keeps_local_verdict_and_scopes_request(error, slice_field):
    clear = slice_field(bars())
    blurry = replace(slice_field(bars(2.8)), chunk_id="blurred")
    sheet, = svd_tile.compose_e1_tile_sheets([blurry, clear])
    transport = Mock(return_value={"items": [
        {"slot": slot, "decision": "PASS", "defect_type": "none"} for slot in ("R1C1", "R1C2")
    ]}, side_effect=RuntimeError("offline failure") if error else None)
    gate = AdapterStage3QualityGate(transport, policy=HarnessPolicy(max_retries=0))
    results = gate.evaluate_sheets([sheet])
    transport.assert_called_once()
    request, = transport.call_args.args
    assert slots(request) == ["R1C2"] and "R1C1" not in request.prompt
    assert "Black-and-yellow diagonal hatching" in request.prompt
    assert results["blurred"].verdict_code == "fail_blur_smear"
    assert results[clear.chunk_id].verdict_code == ("unverified" if error else "pass")


def test_midtone_spread_uses_three_partitions_and_ignores_peripheral_labels(slice_field):
    patch = np.full((88, 120, 3), 210, np.uint8)
    patch[:, 75:90] = 10
    patch[:22, :24] = 110
    assert slice_field(patch).midtone_anomaly_score == 0.0
    patch[22:66, :12] = 110
    # Fractions peak at 12/30, 12/24 and 12/20. All three bin medians are zero.
    assert slice_field(patch).midtone_anomaly_score == pytest.approx(0.5)
    patch[22:66, 12:24] = 255
    # The 12 saturated columns have no observable ink strength.
    assert slice_field(patch).midtone_anomaly_score == pytest.approx(1.0)


def test_session_priority_preserves_export_order_and_reads_older_drafts(tmp_path, monkeypatch):
    monkeypatch.setattr(lcd_processor, "_inner_quad", lambda _: None)
    fields = tuple(TemplateFieldSpec(key, key, (0, i / 5, 1, (i + 1) / 5), export_order=i)
                   for i, key in enumerate(("auto_flat", "auto_uneven", "manual_flat", "manual_uneven")))
    template = replace(TEMPLATE, fields=fields)
    tr = Transports()
    tr.photos[0] = dict(screen(template, auto_flat="1", auto_uneven="2", manual_flat="3", manual_uneven="bad"),
                        lcd_box_1000=[0, 0, 1000, 1000], text_top_direction="top")
    tr.defects["R1C3"] = "ghost_or_faded"
    pixels = np.full((440, 240, 3), 210, np.uint8)
    pixels[:, 150:180] = 10
    pixels[88:176, :24] = pixels[264:, :24] = 110
    path = tmp_path / "20261206120000.png"
    path.write_bytes(photo(pixels).clean_png_bytes)
    with SQLiteDeviceRepository(tmp_path / "review.db") as repo:
        controller = make_controller(repo, tr)
        controller.save_serial_template(SERIAL, template)
        session = controller.open_lcd_session(SERIAL, [path])
        items = session.active_items()
        assert [item.field_key for item in items] == [field.field_key for field in fields]
        assert [item.priority_score for item in items] == pytest.approx([0, 0.5, 1, 1.5])
        assert session.review_items_by_priority() == items[::-1]
        payload, media = dump_draft(session)
        old = json.loads(payload)
        for item in old["items"]:
            del item["priority_score"]
        restore_draft(session, json.dumps(old), media)
        assert [item.priority_score for item in session.active_items()] == [0.0] * 4
        assert session.review_items_by_priority() == session.active_items()


def test_m2_contracts_import_without_numpy_or_cv2(tmp_path):
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-c", "import sys; "
                    "from b3_cropper.contracts import PhotoReviewStatus, ReviewMode; "
                    "assert {'cv2', 'numpy'}.isdisjoint(sys.modules)"], cwd=tmp_path, env=env, check=True)
