"""Package, schema, review and durable export contracts at their public entry points."""

import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from test_lcd_pipeline_e2e import approve_clear_fields
from PIL import Image

import b3_cropper
import b3_vision_ai
from b3_controller import ExamController, ExportResult, Stage2CpuProcessor, TileRenderer
from b3_cropper import DefaultStage2CpuProcessor, doc_cropper, photo_masker, svd_tile
from b3_cropper.contracts import B3Error, DEFAULT_GENERIC_SPEC, ModelSpec, ScreenRule
from b3_device_db import DeviceDBError, SQLiteDeviceRepository
from b3_exporter import CsvTxtExporter
from b3_vision_ai import AdapterStage1Extractor, AdapterStage3QualityGate, AdapterVisionAI, HarnessPolicy, VisionError
from test_controller_e2e import DEVICE, write_catalog
from test_lcd_db import CHUNK, finalize
from test_lcd_pipeline_e2e import FLOW, MASS, PANEL, SERIAL, Transports, csv_row, screen
from test_lcd_vision_stages import photo, sheet


@pytest.fixture
def repo(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "review.db") as repository:
        yield repository


@pytest.fixture
def transport():
    result = Transports()
    result.photos[0] = screen(flow="1.20", bam_mass="0.003")
    return result


@pytest.fixture
def controller(repo, transport, tmp_path):
    policy = HarnessPolicy(max_retries=0)
    return ExamController(
        cropper=doc_cropper, masker=photo_masker, ocr=Mock(), vision=Mock(), repo=repo,
        exporter=CsvTxtExporter(), stage2_cpu=DefaultStage2CpuProcessor(),
        stage1=AdapterStage1Extractor(transport.locate, policy=policy),
        stage3=AdapterStage3QualityGate(transport.gate, policy=policy), user_preset_dir=tmp_path / "presets",
    )


@pytest.fixture
def paths(make_photo):
    return [make_photo("20261020_090000.jpg", size=(240, 160))]


def test_package_root_exports():
    root = str(Path(__file__).resolve().parents[1])
    subprocess.run(
        [sys.executable, "-c", "import sys, b3_cropper; "
         "assert not {'cv2', 'numpy', 'PIL', 'pypdfium2'}.intersection(sys.modules)"],
        check=True,
        env={**os.environ, "PYTHONPATH": root},
    )
    exports = {"svd_tile": svd_tile, "crop_document": doc_cropper.crop_document,
               "detect_cells_for_editor": doc_cropper.detect_cells_for_editor, "mask_photos": photo_masker.mask_photos}
    for name, expected in exports.items():
        assert name in b3_cropper.__all__ and getattr(b3_cropper, name) is expected
    assert "TransportFn" in b3_vision_ai.__all__ and b3_vision_ai.TransportFn is b3_vision_ai.client.TransportFn
    cpu = DefaultStage2CpuProcessor()
    assert isinstance(cpu, Stage2CpuProcessor) and isinstance(cpu, TileRenderer)


def assert_strict(schema):
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
        for child in schema["properties"].values():
            assert_strict(child)
    if "items" in schema:
        assert_strict(schema["items"])


def test_screen_and_gate_schemas():
    adapter = AdapterVisionAI(Mock())
    rules = tuple(ScreenRule(key, key) for key in ("b", "unknown", "a", "b"))
    _, schema = adapter.build_screen_prompt(ModelSpec("meter", "generic", rules))
    assert schema["properties"]["screen_type"]["enum"] == ["b", "a", "unknown"]
    assert_strict(schema)
    assert_strict(adapter.build_screen_prompt(DEFAULT_GENERIC_SPEC)[1])
    send = Mock(return_value={"items": [{"slot": "R1C1", "decision": "PASS", "defect_type": "none"}]})
    AdapterStage3QualityGate(send).evaluate_sheets([sheet(1, "R1C1")])
    assert_strict(send.call_args.args[0].json_schema)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_stage1_schema_and_partial_mock_values(count):
    other = replace(PANEL, template_key="other", fields=(replace(FLOW, field_key="extra"),))
    send = Mock(return_value=screen(flow=" 12 ") if count else screen())
    result, = AdapterStage1Extractor(send).extract_photos([photo(1)], (PANEL, other)[:count])
    request = send.call_args.args[0]
    assert_strict(request.json_schema)
    props = request.json_schema["properties"]
    if count:
        assert props["values"]["required"] == ["flow", "bam_mass"] + (["extra"] if count == 2 else [])
        assert result.values_dict() == {"flow": "12", "bam_mass": ""}
        assert '"" for every field on an unknown screen' in request.prompt
    else:
        assert "values" not in props and result.status == "discovery"


@pytest.mark.parametrize(("templates", "code"), [
    ([replace(PANEL, fields=())], "INVALID_TEMPLATE"),
    ([replace(PANEL, template_key="  Unknown ")], "INVALID_TEMPLATE_KEY"),
    ([PANEL, PANEL], "INVALID_TEMPLATE_KEY"),
    ([replace(PANEL, fields=(FLOW, FLOW))], "INVALID_TEMPLATE"),
])
def test_invalid_stage1_template_before_transport(templates, code):
    send = Mock()
    with pytest.raises(VisionError) as error:
        AdapterStage1Extractor(send).extract_photos([photo(1)], templates)
    assert error.value.code == code
    send.assert_not_called()


def test_total_enum_budget_includes_unknown_and_orientation():
    templates = [replace(PANEL, template_key=f"panel{i}") for i in range(996)]
    adapter = AdapterStage1Extractor(Mock())
    assert adapter.extract_photos([], templates[:-1]) == []
    with pytest.raises(VisionError) as error:
        adapter.extract_photos([], templates)
    assert error.value.code == "INVALID_TEMPLATE_KEY"


@pytest.mark.parametrize("template", [
    replace(PANEL, fields=()), replace(PANEL, template_key=" Unknown "),
    replace(PANEL, fields=(FLOW, FLOW)), replace(PANEL, fields=(replace(FLOW, field_key=" "),)),
])
def test_invalid_template_repository(repo, template):
    with pytest.raises(DeviceDBError) as error:
        repo.upsert_serial_template(SERIAL, template)
    assert error.value.code == "INVALID_TEMPLATE" and repo.get_by_serial(SERIAL) is None


def test_registration_flag(controller, repo):
    device = repo.ensure_device(SERIAL)
    controller.save_serial_template(SERIAL, PANEL)
    for hint in ("", "SAMPLING_STD"):
        assert not controller.resolve_exam_target(SERIAL, model_code_hint=hint).device_registered
    controller.confirm_device(device)
    assert controller.resolve_exam_target(SERIAL).device_registered


def test_controller_public_queries(controller, paths, tmp_path):
    builtin = controller.get_preset("ktl_record_default")
    custom = dict(builtin, preset_id="custom")
    controller.save_preset(custom, tmp_path / "presets")
    assert controller.get_preset("custom") == custom
    with pytest.raises(B3Error, match="Unknown preset") as error:
        controller.get_preset("../custom")
    assert error.value.code == "PRESET_NOT_FOUND"
    assert controller.get_catalog_version() is None
    controller.import_approval_catalog(write_catalog(tmp_path / "test.xlsx", [DEVICE]), source_version="v3")
    assert controller.get_catalog_version() == "v3"
    controller.save_serial_template(SERIAL, PANEL)
    session = controller.open_lcd_session(SERIAL, paths)
    edited = session.edit_field(0, "flow", "7")
    assert approve_clear_fields(session) == 1
    result = session.finalize_exam(output_dir=tmp_path / "outputs")
    assert isinstance(result, ExportResult)
    summary, = controller.list_lcd_exam_summaries()
    assert summary["exam_log_id"] == result.exam_log_id and summary["export_state"] == "exported"
    assert controller.list_lcd_exam_summaries(SERIAL) == [summary]
    assert controller.list_lcd_exam_summaries("elsewhere") == []
    chunks = controller.list_exam_chunks_metadata(result.exam_log_id)
    correction, = controller.list_human_corrections(SERIAL)
    assert controller.list_human_corrections() == [correction]
    assert controller.list_human_corrections("elsewhere") == []
    assert correction["fixed_value"] == "7" and correction["chunk_reading_id"] == chunks[0]["id"]
    assert controller.get_chunk_png(chunks[0]["id"]) == edited.chunk_png_bytes
    assert controller.get_chunk_png(-1) is None


@pytest.mark.parametrize("excluded", [False, True])
def test_preview_and_delete_restore_discovery(controller, paths, transport, make_photo, excluded):
    paths.append(make_photo("20261020_090001.jpg", size=(241, 160)))
    other = replace(PANEL, template_key="other")
    transport.photos[1] = screen(other, flow="2", bam_mass="0.1")
    session = controller.open_lcd_session(SERIAL, paths)
    preview = session.preview_lcd_panel(0, panel_mode="tft_inner_white", canon_wh=(120, 80))
    with Image.open(BytesIO(preview)) as image:
        assert image.size == (240, 160)
    cpu = DefaultStage2CpuProcessor()
    assert preview == cpu.extract_lcd_panel(session.batch.screens[0], session.stage1_by_photo[0],
                                            panel_mode="tft_inner_white", canon_wh=(120, 80))[0]
    session.save_template_and_reread(PANEL)
    session.save_template_and_reread(other, photo_indices=[1])
    if excluded:
        session.exclude_photo(0, "temporary")
    others = [item for item in session.active_items() if item.photo_index == 1]
    token = session.request_token
    assert session.delete_template(PANEL.template_key) and session.request_token > token
    assert 0 not in session.active_template_by_photo
    if excluded:
        assert session.excluded_photos[0] == "temporary"
    else:
        assert session.stage1_by_photo[0].status == "discovery" and not session.stage1_by_photo[0].raw_values
        assert 0 not in session.excluded_photos
        assert session.preview_panel_by_photo[0] == cpu.extract_lcd_panel(
            session.batch.screens[0], session.stage1_by_photo[0])[0]
    assert session.active_items() == others and all(item.photo_index == 1 for item in others)
    assert list(session.templates.values()) == controller.list_serial_templates(SERIAL) == [other]
    assert session.delete_template(PANEL.template_key) is False


def test_caution_refresh_and_transaction_guard(controller, paths, tmp_path):
    controller.save_serial_template(SERIAL, PANEL)
    reviewed = controller.open_lcd_session(SERIAL, paths, review_mode="ai_assisted")
    stale = controller.open_lcd_session(SERIAL, paths, review_mode="ai_assisted")
    assert reviewed.confirm_all_auto() == 0
    with SQLiteDeviceRepository(tmp_path / "review.db") as concurrent:
        concurrent.upsert_serial_template(SERIAL, replace(PANEL, fields=(replace(FLOW, caution_count=1), MASS)))
    assert stale.confirm_all_auto() == 0
    assert stale.active_items()[0].status == "needs_check" and not stale.can_finalize()
    with pytest.raises(DeviceDBError) as error:
        reviewed.finalize_exam(output_dir=tmp_path / "reviews")
    assert error.value.code == "CAUTION_REQUIRES_MANUAL_REVIEW"
    assert controller.list_lcd_exam_summaries() == [] and not (tmp_path / "reviews").exists()
    assert reviewed.confirm_all_auto() == 0
    assert reviewed.approve_field(0, "flow").review_action == "force_approved"
    assert reviewed.finalize_exam(output_dir=tmp_path / "reviews").txt_path.is_file()


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("override", [None, "", "2023-12-31"])
def test_pending_export_resume(active, override, controller, repo, transport, paths, tmp_path):
    device = replace(DEVICE, serial_no=SERIAL, maker="Original")
    controller.confirm_device(device, ["2024-10-01"])
    controller.save_serial_template(SERIAL, PANEL)
    original = controller.open_lcd_session(SERIAL, paths)
    approve_clear_fields(original)
    with pytest.raises(B3Error) as error:
        original.finalize_exam(paths[0] / "blocked.csv", prev_exam_override=override)
    assert error.value.code == "WRITE_FAILED"
    pending = repo.get_pending_lcd_exam_snapshot(SERIAL, original.session_uuid)
    log_id, old_device, day, names, values, digests = pending
    assert old_device.maker == "Original"
    assert old_device.last_exam_date == ("2024-10-01" if override is None else override)
    assert (day, names, digests) == ("2026-10-20", [paths[0].name], list(original.batch.sha256_by_name.values()))
    assert values == {"flow": "1.20", "bam_mass": "3"}
    with pytest.raises(DeviceDBError) as conflict:
        repo.get_pending_lcd_exam_snapshot("different", original.session_uuid)
    assert conflict.value.code == "SESSION_CONFLICT"
    transport.locate.reset_mock()
    retry = controller.open_lcd_session(SERIAL, paths if active else [], session_uuid=original.session_uuid, auto_run=active)
    current = controller.confirm_device(replace(device, maker="New"), ["2026-12-01"])
    if active:
        with pytest.raises(B3Error) as unconfirmed:
            retry.finalize_exam(tmp_path)
        assert unconfirmed.value.code == "UNCONFIRMED_VALUES"
        assert approve_clear_fields(retry) == 2
        hashes = retry.batch.sha256_by_name
        batch = retry.batch
        retry.batch = replace(batch, sha256_by_name=dict.fromkeys(hashes, "f" * 64))
        with pytest.raises(DeviceDBError) as mismatch:
            retry.finalize_exam(tmp_path)
        assert mismatch.value.code == "SESSION_CONFLICT"
        retry.batch = batch
    result = retry.finalize_exam(tmp_path, prev_exam_override="2022-11-01")
    expected = [original.batch.photo_first, "2024-10-01" if override is None else override,
                device.approval_no, "Original", SERIAL, "1.20", "3"]
    assert csv_row(result.csv_path) == expected
    assert result.txt_path.read_text(encoding="utf-8-sig").splitlines() == ["\t".join(expected)]
    assert retry.device == current and result.exam_log_id == log_id
    assert repo.get_pending_lcd_exam_snapshot(SERIAL, original.session_uuid) is None
    assert controller.list_lcd_exam_summaries()[0]["export_state"] == "exported"
    assert transport.locate.call_count == int(active)


@pytest.mark.parametrize("change", [
    {"exam_date": "2024-02-28"}, {"photo_first": "replaced.png"}, {"formatted_values": ["99"]},
    {"sha256_by_name": {"synthetic.png": "1" * 64}}, {"serial_no": "elsewhere"},
])
def test_legacy_null_snapshot_checks_original_exam_columns(repo, tmp_path, change):
    log_id, _, _ = finalize(repo)
    with sqlite3.connect(tmp_path / "review.db") as legacy:
        legacy.execute("UPDATE exam_logs SET export_snapshot_json=NULL WHERE id=?", (log_id,))
    with pytest.raises(DeviceDBError) as error:
        finalize(repo, **change)
    assert error.value.code == "SESSION_CONFLICT"
    assert finalize(repo)[0] == log_id and len(repo.list_lcd_exam_summaries()) == 1


def test_named_field_mismatch_with_identical_formatted_values(repo):
    finalize(repo)
    with pytest.raises(DeviceDBError) as error:
        finalize(repo, chunks=(replace(CHUNK, field_key="other"),))
    assert error.value.code == "SESSION_CONFLICT"


def test_directory_retry_after_only_csv_was_written(controller, paths, tmp_path):
    controller.save_serial_template(SERIAL, PANEL)
    session = controller.open_lcd_session(SERIAL, paths)
    approve_clear_fields(session)
    directory = tmp_path / "output"
    blocked_txt = directory / "exam_1.txt"
    blocked_txt.mkdir(parents=True)
    with pytest.raises(B3Error) as error:
        session.finalize_exam(directory)
    assert error.value.code == "WRITE_FAILED"
    summary, = controller.list_lcd_exam_summaries()
    csv_bytes = (directory / "exam_1.csv").read_bytes()
    assert summary["export_state"] == "export_pending"
    retry = controller.open_lcd_session(SERIAL, [], auto_run=False, session_uuid=session.session_uuid)
    result = retry.finalize_exam(tmp_path / "recovered")
    assert result.csv_path.read_bytes() == csv_bytes and result.txt_path.is_file()
    assert controller.list_lcd_exam_summaries() == [dict(summary, export_state="exported")]
