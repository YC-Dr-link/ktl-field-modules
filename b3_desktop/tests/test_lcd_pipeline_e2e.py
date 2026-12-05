"""LCD sessions with generated photos, a real database, and offline AI transports."""

import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from threading import Event
from unittest.mock import Mock
from uuid import UUID

import pytest
from PIL import Image

from b3_controller import ControllerError, ExamController
from b3_cropper import photo_masker, svd_tile
from b3_cropper.contracts import B3Error, DeviceRecord, TemplateFieldSpec, TemplateSpec
from b3_cropper.lcd_processor import DefaultStage2CpuProcessor
from b3_device_db import SQLiteDeviceRepository
from b3_exporter import CsvTxtExporter
from b3_vision_ai import AdapterStage1Extractor, AdapterStage3QualityGate, HarnessPolicy
from conftest import assert_clean_png


SERIAL = "SYNTH-LCD-02"
FLOW = TemplateFieldSpec("flow", "Synthetic flow", (.1, .1, .8, .45), export_order=1)
MASS = TemplateFieldSpec("bam_mass", "Synthetic mass", (.1, .5, .8, .85), convert="x1000", export_order=2)
PANEL = TemplateSpec("synthetic_panel", canon_w=100, canon_h=80, fields=(FLOW, MASS))
F1 = replace(FLOW, field_key="f1")
F2 = replace(MASS, field_key="f2")
PAIR = replace(PANEL, fields=(F1, F2))


def screen(template=PANEL, **values):
    return dict(screen_type=template.template_key, text_top_direction="right",
                lcd_box_1000=[100, 100, 800, 800], values=values)


def slots(request):
    return request.json_schema["properties"]["items"]["items"]["properties"]["slot"]["enum"]


class Transports:
    def __init__(self):
        self.photos = {}
        self.defects = {}
        self.locate = Mock(side_effect=self._locate)
        self.gate = Mock(side_effect=self._gate)

    def _locate(self, request):
        # Width encodes which generated photo reached the transport, even for a single-photo retry.
        with Image.open(BytesIO(request.png_bytes)) as image:
            return self.photos[image.width - 240]

    def _gate(self, request):
        answers = []
        for slot in slots(request):
            defect = self.defects.get(slot, "none")
            if defect is not None:
                answers.append(dict(slot=slot, decision="PASS" if defect == "none" else "FAIL", defect_type=defect))
        return {"items": answers}


@pytest.fixture
def photos(make_photo):
    return [make_photo(f"synthetic_20261020_09000{i}.jpg", size=(240 + i, 160), metadata=True)
            for i in range(3)]


@pytest.fixture
def repo(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "synthetic.sqlite") as repository:
        yield repository


@pytest.fixture
def transport():
    return Transports()


def make_controller(repo, transport, **components):
    policy = HarnessPolicy(max_retries=0)
    config = dict(stage1=AdapterStage1Extractor(transport.locate, policy=policy),
                  stage2=DefaultStage2CpuProcessor(), stage3=AdapterStage3QualityGate(transport.gate, policy=policy),
                  tile_renderer=svd_tile)
    config.update(components)
    return ExamController(cropper=Mock(), ocr=Mock(), vision=Mock(), repo=repo, masker=photo_masker,
                          exporter=CsvTxtExporter(), **config)


@pytest.fixture
def controller(repo, transport):
    return make_controller(repo, transport)


def csv_row(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        row, = csv.reader(stream)
        return row


def test_first_template_immediately_reads_reviews_and_exports(repo, transport, photos, tmp_path):
    controller = make_controller(repo, transport, tile_renderer=None,
                                 compose_sheets=svd_tile.compose_e1_tile_sheets,
                                 render_diag_png=svd_tile.render_color_svd_diag_png)
    transport.photos[0] = screen(flow=" 12.40 ", bam_mass="0.869")
    session = controller.open_lcd_session("  " + SERIAL, photos[:1], auto_run=False)
    assert session.serial_no == SERIAL and UUID(session.session_uuid).version == 4
    assert session.device is None and session.request_token == 0 and not session.templates
    assert not session.can_finalize()
    session.run_pipeline()
    assert session.stage1_by_photo[0].status == "discovery"
    assert session.stage1_by_photo[0].rot_cw == 270
    preview = session.preview_panel_by_photo[0]
    assert_clean_png(preview)
    with Image.open(BytesIO(preview)) as panel:
        assert panel.height > panel.width  # The source box was landscape.
    assert not session.items and not session.can_finalize()
    transport.gate.assert_not_called()

    saved = session.save_template_and_reread(replace(PANEL, ref_flat_png=preview))
    assert controller.list_serial_templates(SERIAL) == [saved]
    assert session.device.model_code == "UNREGISTERED"
    assert session.request_token == 2 and session.stage1_by_photo[0].status == "ok"
    assert transport.locate.call_count == 2
    assert set(session.items) == {(0, saved.revision, "flow"), (0, saved.revision, "bam_mass")}
    for item in session.active_items():
        assert (item.status, item.gate_verdict, item.review_action) == ("auto", "pass", "pending")
        assert_clean_png(item.diag_png_bytes)
        with Image.open(BytesIO(item.chunk_png_bytes)) as chunk:
            assert chunk.mode == "RGB" and chunk.height == 88
    transport.gate.assert_called_once()
    req, = transport.gate.call_args.args
    assert slots(req) == ["R1C1", "R1C2"]
    assert_clean_png(req.sheet_png_bytes)
    instructions = req.prompt + json.dumps(req.json_schema)
    for private in (SERIAL, PANEL.template_key, FLOW.field_key, MASS.field_key, "12.40", "0.869"):
        assert private not in instructions
    assert session.confirm_all_auto() == 2 and session.can_finalize()
    path = session.finalize_exam(tmp_path / "first.csv")
    assert csv_row(path) == [session.batch.photo_first, "", "", "", SERIAL, "12.40", "869"]
    summary, = repo.list_lcd_exam_summaries(SERIAL)
    assert (summary.session_uuid, summary.exam_date, summary.export_state, summary.values) == (
        session.session_uuid, "2026-10-20", "exported", ("12.40", "869"))
    assert len(repo.list_exam_chunks_metadata(summary.exam_log_id)) == 2


def test_mixed_folder_filters_sticker_and_orders_both_templates(controller, repo, transport, photos, tmp_path):
    flow = replace(PANEL, template_key="alicat", fields=(replace(FLOW, export_order=7),
                   replace(FLOW, field_key="offset", export_order=0), replace(MASS, export_csv=False)))
    mass = replace(PANEL, template_key="bam_cal", fields=(MASS,))
    for template in (flow, mass):
        controller.save_serial_template(SERIAL, template)
    transport.photos.update({0: screen(flow, flow="74.0", offset="13", bam_mass="777.7"),
                             1: dict(screen_type="unknown", text_top_direction="top", values={"offset": "999"}),
                             2: screen(mass, bam_mass="0.8685")})
    session = controller.open_lcd_session(SERIAL, photos[::-1])
    assert session.excluded_photos == {1: "auto_non_lcd_unknown"}
    assert set(session.preview_panel_by_photo) == {0, 2}
    assert [s.screen_type for s in session.stage1_by_photo.values()] == ["alicat", "unknown", "bam_cal"]
    assert [(i.photo_index, i.field_key) for i in session.active_items()] == [
        (0, "offset"), (0, "bam_mass"), (0, "flow"), (2, "bam_mass")]
    assert session.confirm_all_auto() == 4 and session.can_finalize()
    assert csv_row(session.finalize_exam(tmp_path / "mixed.csv"))[5:] == ["13", "74.0", "869"]
    summary, = repo.list_lcd_exam_summaries()
    assert {c["photo_index"] for c in repo.list_exam_chunks_metadata(summary.exam_log_id)} == {0, 2}


def test_reassign_unknown_then_replace_revision_while_old_response_is_pending(
    controller, transport, photos, monkeypatch,
):
    controller.save_serial_template(SERIAL, PAIR)
    other = controller.save_serial_template(SERIAL, replace(PAIR, template_key="synthetic_other"))
    transport.photos.update({0: screen(other, f1="1", f2="2"), 1: dict(screen_type="unknown", text_top_direction="top")})
    session = controller.open_lcd_session(SERIAL, photos[:2])
    session.confirm_all_auto()
    untouched = list(session.active_items())
    transport.photos[1] = screen(PAIR, f1="7", f2="8")
    assigned = session.assign_template_and_reread(1, PAIR.template_key)
    assert [(i.photo_index, i.field_key) for i in assigned] == [(1, "f1"), (1, "f2")]
    assert not session.excluded_photos and session.stage1_by_photo[1].photo_index == 1
    restricted = transport.locate.call_args.args[0].json_schema["properties"]["screen_type"]["enum"]
    assert restricted == [PAIR.template_key, "unknown"]

    old_readings, old_items = session.stage1_by_photo.copy(), session.items.copy()
    delayed, resume = Event(), Event()
    original = transport.gate.side_effect

    def delayed_gate(request):
        if not delayed.is_set():
            delayed.set()
            assert resume.wait(10)
        return original(request)

    monkeypatch.setattr(transport.gate, "side_effect", delayed_gate)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.run_pipeline, [1])
        try:
            assert delayed.wait(5)
            token = session.request_token
            assert 1 not in session.stage1_by_photo and 1 not in session.preview_panel_by_photo
            assert session.active_items() == untouched
            transport.photos[1] = screen(PAIR, f1="71", f2="81")
            saved = session.save_template_and_reread(replace(PAIR, canon_w=101), photo_indices=[1])
        finally:
            resume.set()
        with pytest.raises(ControllerError) as late:
            future.result()
    assert late.value.code == "STALE_REQUEST_TOKEN"
    before = (session.stage1_by_photo.copy(), session.preview_panel_by_photo.copy(),
              session.excluded_photos.copy(), session.items.copy())
    with pytest.raises(ControllerError) as stale:
        session.commit_pipeline_output(token, stage1_by_photo=old_readings, preview_panel_by_photo={1: b"old"},
                                       excluded_photos={1: "old"}, items=old_items)
    assert stale.value.code == "STALE_REQUEST_TOKEN"
    assert before == (session.stage1_by_photo, session.preview_panel_by_photo, session.excluded_photos, session.items)
    assert saved.revision == 2 and session.active_items()[:2] == untouched
    assert [i.ai_raw_value for i in session.active_items()[2:]] == ["71", "81"]
    assert set(session.items) == {(0, 1, "f1"), (0, 1, "f2"), (1, 2, "f1"), (1, 2, "f2")}
    with pytest.raises(ControllerError):
        session.approve_field(1, "f1", template_revision=1)
    transport.photos[1] = screen(other, f1="3", f2="4")
    reassigned = session.assign_template_and_reread(1, other.template_key)
    assert [(i.template_key, i.ai_raw_value) for i in reassigned] == [
        (other.template_key, "3"), (other.template_key, "4")]
    assert (1, 2, "f1") not in session.items


def test_field_review_independence_exclusions_and_failed_photo(controller, repo, transport, photos, tmp_path):
    controller.save_serial_template(SERIAL, PAIR)
    transport.photos.update({0: screen(PAIR, f1="9.10", f2="0.860"), 1: {}, 2: screen(PAIR, f1="77", f2="0.10")})
    transport.defects["R1C2"] = "blur_smear"
    session = controller.open_lcd_session(SERIAL, photos)
    assert session.stage1_by_photo[1].status == "failed" and 1 not in session.excluded_photos
    f1, f2, other1, other2 = session.active_items()
    assert (f1.status, f2.status, f2.gate_verdict) == ("auto", "needs_check", "fail_blur_smear")
    assert session.approve_field(0, "f1", template_revision=1).review_action == "auto_confirmed"
    assert session.items[(0, 1, "f2")] == f2 and session.items[(2, 1, "f1")] == other1
    path = tmp_path / "review.csv"
    with pytest.raises(ControllerError) as unresolved:
        session.finalize_exam(path)
    assert unresolved.value.code == "UNCONFIRMED_VALUES" and not path.exists()
    for invalid in (" ", "Infinity", "NaN", "words"):
        with pytest.raises(B3Error) as bad_value:
            session.edit_field(0, "f2", invalid)
        assert bad_value.value.code == "INVALID_VALUE"
        assert session.items[(0, 1, "f2")] == f2
    assert session.edit_field(0, "f2", " 0.869 ").final_value == "0.869"
    for operation in (lambda: session.exclude_photo(1, " "), lambda: session.exclude_field(2, "f2", " ")):
        with pytest.raises(ControllerError) as no_reason:
            operation()
        assert no_reason.value.code == "MISSING_EXCLUDE_REASON"
    assert session.items[(2, 1, "f2")] == other2
    excluded = session.exclude_field(2, "f2", " synthetic glare ")
    assert (excluded.review_action, excluded.exclude_reason) == ("excluded", "synthetic glare")
    assert session.confirm_all_auto() == 1 and not session.can_finalize()  # Failed photo still present.
    session.exclude_photo(1, " unreadable ")
    assert session.excluded_photos == {1: "unreadable"} and session.can_finalize()
    with pytest.raises(ControllerError) as bad_day:
        session.finalize_exam(path, exam_date="2026-02-30")
    assert bad_day.value.code == "INVALID_EXAM_DATE" and not repo.list_lcd_exam_summaries()
    assert csv_row(session.finalize_exam(path))[5:] == ["9.10", "869", "77"]


def test_snapshot_survives_write_failure_and_retry_and_records_correction_once(
    controller, repo, transport, photos, tmp_path,
):
    record = DeviceRecord(SERIAL, "SYNTH-M", "Synthetic panel", "SYNTH-MAKER", "SYNTH-A", "", "")
    repo.register_device(record, ["2025-10-15"])
    controller.save_serial_template(SERIAL, PAIR)
    transport.photos[0] = screen(PAIR, f1="8", f2="0.860")
    transport.defects["R1C2"] = "blur_smear"
    session = controller.open_lcd_session(SERIAL, photos[:1], session_uuid="synthetic-repeat")
    session.confirm_all_auto()
    edited = session.edit_field(0, "f2", "0.869")
    # A regular file cannot be the parent of the output file.
    with pytest.raises(B3Error) as write:
        session.finalize_exam(photos[0] / "blocked.csv", exam_date="2026. 10. 20.")
    assert write.value.code == "WRITE_FAILED"
    pending, = repo.list_lcd_exam_summaries(SERIAL)
    assert pending.export_state == "export_pending"
    assert repo.lookup_for_exam(SERIAL)[0].last_exam_date == "2026-10-20"
    path = session.finalize_exam(tmp_path / "audit.csv")
    expected = [session.batch.photo_first, "2025-10-15", "SYNTH-A", "SYNTH-MAKER", SERIAL, "8", "869"]
    assert csv_row(path) == expected
    assert csv_row(session.finalize_exam(path)) == expected
    assert session.device.last_exam_date == "2026-10-20"
    assert repo.list_lcd_exam_summaries(SERIAL) == [replace(pending, export_state="exported")]
    first, second = repo.list_exam_chunks_metadata(pending.exam_log_id)
    assert (first["field_key"], second["field_key"], second["review_action"]) == ("f1", "f2", "edited")
    correction, = repo.list_human_corrections(SERIAL)
    assert (correction.chunk_reading_id, correction.wrong_value, correction.fixed_value) == (
        second["id"], "0.860", "0.869")
    blob = repo.get_chunk_png(correction.chunk_reading_id)
    assert blob == edited.chunk_png_bytes
    with Image.open(BytesIO(blob)) as image:
        assert image.mode == "RGB" and image.height == 88
        assert image.getchannel("R").tobytes() != image.getchannel("G").tobytes()
    with closing(sqlite3.connect(tmp_path / "synthetic.sqlite")) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(human_corrections)")}
        assert columns == {"id", "chunk_reading_id", "wrong_value", "fixed_value", "gate_verdict", "created_at"}
        fk, = db.execute("PRAGMA foreign_key_list(human_corrections)")
        assert fk[2:5] == ("exam_chunk_readings", "chunk_reading_id", "id")
    transport.defects.clear()
    next_session = controller.open_lcd_session(SERIAL, photos[:1])
    assert [f.caution_count for f in next_session.templates[PAIR.template_key].fields] == [0, 1]
    first, second = next_session.active_items()
    assert first.status == "auto" and (second.gate_verdict, second.status) == ("pass", "needs_check")
    assert next_session.approve_field(0, "f2").review_action == "force_approved"


def test_format_gate_blind_sheet_capacity_and_missing_verdict(controller, transport, photos):
    fields = tuple(replace(FLOW, field_key=f"synthetic_{i}") for i in range(12))
    template = controller.save_serial_template(SERIAL, replace(PANEL, fields=fields))
    values = {field.field_key: str(7100 + i) for i, field in enumerate(fields)}
    values[fields[0].field_key] = "bad"
    del values[fields[1].field_key]
    transport.photos[0] = screen(template, **values)
    transport.defects["R1C1"] = None
    session = controller.open_lcd_session(SERIAL, photos[:1])
    assert [len(slots(call.args[0])) for call in transport.gate.call_args_list] == [9, 1]
    expected = ["fail_format", "fail_format", "unverified", *(["pass"] * 8), "unverified"]
    for field, verdict in zip(fields, expected, strict=True):
        item = session.items[(0, 1, field.field_key)]
        assert item.gate_verdict == verdict and item.review_action == "pending"
        assert item.status == ("auto" if verdict == "pass" else "needs_check")
    transport.photos[0] = screen(template)
    session.run_pipeline([0])
    assert transport.gate.call_count == 2
    assert all(i.gate_verdict == "fail_format" for i in session.active_items())


def test_manual_exclusions_and_zero_exportable_values(controller, transport, photos):
    controller.save_serial_template(SERIAL, replace(PANEL, fields=(FLOW, replace(MASS, export_csv=False))))
    transport.photos.update({0: screen(flow="123", bam_mass="0.45"), 1: screen(flow="3", bam_mass="0.1")})
    session = controller.open_lcd_session(SERIAL, photos[:2])
    session.exclude_photo(1, "auto_non_lcd_unknown")  # User reasons can coincide with the automatic label.
    assert not any(k[0] == 1 for k in session.items)
    session.run_pipeline()
    assert transport.locate.call_count == 3 and session.excluded_photos == {1: "auto_non_lcd_unknown"}
    session.exclude_field(0, "flow", "synthetic glare")
    assert session.confirm_all_auto() == 1 and not session.can_finalize()
    session.exclude_photo(0, "synthetic unreadable")
    assert not session.active_items() and not session.can_finalize()


def test_missing_chunk_verdict_and_retry_after_failed_read(repo, transport, photos, monkeypatch):
    gate = AdapterStage3QualityGate(transport.gate, policy=HarnessPolicy(max_retries=0))
    evaluate = gate.evaluate_sheets

    def partial_result(sheets):
        verdicts = evaluate(sheets)
        _, missing_id = sheets[0].slot_to_chunk_id[-1]
        del verdicts[missing_id]
        return verdicts

    monkeypatch.setattr(gate, "evaluate_sheets", partial_result)
    controller = make_controller(repo, transport, stage3=gate)
    controller.save_serial_template(SERIAL, PANEL)
    transport.photos[0] = {}
    session = controller.open_lcd_session(SERIAL, photos[:1])
    assert session.stage1_by_photo[0].status == "failed" and not session.can_finalize()
    transport.photos[0] = screen(flow="3.00", bam_mass="0.123")
    session.run_pipeline([0])
    first, second = session.active_items()
    assert first.status == "auto"
    assert (second.gate_verdict, second.status, second.review_action) == ("unverified", "needs_check", "pending")
    assert session.confirm_all_auto() == 1 and not session.can_finalize()
    session.approve_field(0, second.field_key)
    assert session.can_finalize()


def test_retry_preserves_explicit_previous_date_and_txt_encoding(controller, repo, transport, photos, tmp_path):
    repo.register_device(DeviceRecord(SERIAL, "SYNTH", "", "합성", "", "", ""), ["2024-01-01"])
    controller.save_serial_template(SERIAL, PANEL)
    transport.photos[0] = screen(flow="12.10", bam_mass="0.003")
    session = controller.open_lcd_session(SERIAL, photos[:1])
    session.confirm_all_auto()
    with pytest.raises(B3Error) as failure:
        session.finalize_exam(photos[0] / "blocked.txt", prev_exam_override="2025-05-01", fmt="txt", encoding="cp949")
    assert failure.value.code == "WRITE_FAILED"
    path = session.finalize_exam(tmp_path / "retry.txt", fmt="txt", encoding="cp949")
    assert path.read_text(encoding="cp949").splitlines() == [
        "\t".join((session.batch.photo_first, "2025-05-01", "", "합성", SERIAL, "12.10", "3"))]


def test_same_revision_format_change_invalidates_old_reviews(controller, transport, photos):
    controller.save_serial_template(SERIAL, PANEL)
    transport.photos.update({i: screen(flow="12.4", bam_mass="0.12") for i in (0, 1)})
    session = controller.open_lcd_session(SERIAL, photos[:2])
    assert session.confirm_all_auto() == 4
    revised = session.save_template_and_reread(
        replace(PANEL, fields=(replace(FLOW, format_regex="[0-9]+"), MASS)), photo_indices=[1])
    assert revised.revision == PANEL.revision
    assert set(session.items) == {(1, revised.revision, "flow"), (1, revised.revision, "bam_mass")}
    flow, mass = session.active_items()
    assert (flow.gate_verdict, flow.status, flow.review_action) == ("fail_format", "needs_check", "pending")
    assert (mass.gate_verdict, mass.status, mass.review_action) == ("pass", "auto", "pending")
    session.confirm_all_auto()
    session.edit_field(1, "flow", "12")
    assert not session.can_finalize()
    session.run_pipeline([0])
    assert session.items[(1, revised.revision, "flow")].final_value == "12"
    assert session.items[(0, revised.revision, "flow")].review_action == "pending"


def test_stage_zero_validation_and_template_wrappers(repo, transport):
    for missing in ("stage1", "stage2", "stage3", "tile_renderer"):
        controller = make_controller(repo, transport, **{missing: None})
        with pytest.raises(ControllerError) as error:
            controller.open_lcd_session(SERIAL, [])
        assert error.value.code == "MISSING_LCD_COMPONENTS"
    controller = make_controller(repo, transport)
    with pytest.raises(ControllerError) as error:
        controller.open_lcd_session(" ", [])
    assert error.value.code == "INVALID_SERIAL"
    assert controller.save_serial_template(SERIAL, PANEL) == PANEL
    controller.delete_serial_template(SERIAL, PANEL.template_key)
    assert controller.list_serial_templates(SERIAL) == []
