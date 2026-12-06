"""Regression cases at the SQLite, provider and operator review boundaries."""

import re
import sqlite3
from dataclasses import replace
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest

from test_lcd_pipeline_e2e import approve_clear_fields

from b3_controller import ControllerError, ExamController
from b3_cropper.contracts import B3Error, CropError, DefectType, GateVerdictCode, LocalCrop, PageCropBundle, Stage1Result
from b3_cropper.lcd_processor import DefaultStage2CpuProcessor
from b3_device_db import DeviceDBError, SQLiteDeviceRepository
from b3_device_db import repository
from b3_vision_ai import AdapterStage1Extractor, AdapterStage3QualityGate, HarnessPolicy
from test_controller_e2e import DEVICE
from test_lcd_db import CHUNK, finalize
from test_lcd_pipeline_e2e import FLOW, MASS, PANEL, SERIAL, Transports, make_controller, screen, slots
from test_lcd_vision_stages import photo, sheet


@pytest.fixture
def repo(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "devices.sqlite") as repository:
        yield repository


@pytest.fixture
def photos(make_photo):
    return [make_photo(f"20261020_09000{i}.jpg", size=(240 + i, 160)) for i in range(3)]


@pytest.fixture
def transport():
    provider = Transports()
    provider.photos.update({i: screen(flow="1.2", bam_mass="0.810") for i in range(3)})
    return provider


@pytest.fixture
def controller(repo, transport):
    ctrl = make_controller(repo, transport)
    ctrl.save_serial_template(SERIAL, PANEL)
    return ctrl


def pdf_controller(repo, vision, tmp_path, serial=SERIAL):
    key = LocalCrop("serial_no", b"serial", (0, 0, 1, 1))
    ai = (replace(photo(1), tag="past_dates"), replace(photo(2), tag="custom"))
    pages = [PageCropBundle(i, key, (key,), ai) for i in (0, 1)]
    cropper = SimpleNamespace(crop_document=Mock(return_value=pages), list_presets=Mock(return_value=["saved"]))

    def read(crops, *, only=None, exclude=None):
        if only:
            return {"serial_no": (serial, "auto")}
        return {"model_code": ("MODEL", "auto"), "acquisition_date": ("2020-01-01", "auto")}

    ctrl = ExamController(cropper=cropper, repo=repo, ocr=SimpleNamespace(read_crops=read),
                          vision=vision, masker=Mock(), exporter=Mock(), user_preset_dir=tmp_path)
    return ctrl, cropper


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("cause", [RuntimeError, TimeoutError, lambda: B3Error("UPSTREAM", "offline")])
def test_pdf_crop_failure_is_local_and_preset_directory_is_inherited(repo, tmp_path, resume, cause):
    vision = Mock()
    vision.read_past_dates.side_effect = [cause(), []]
    vision.read_field_crop.side_effect = [cause(), ("42", "auto")]
    ctrl, cropper = pdf_controller(repo, vision, tmp_path)
    preset, = ctrl.list_presets()
    if resume:
        first = ctrl.ingest_page_with_serial("form.pdf", 0, SERIAL, preset)
        second = ctrl.ingest_page_with_serial("form.pdf", 1, SERIAL, preset, user_dir=tmp_path / "override")
        assert cropper.crop_document.call_args_list[1].kwargs["user_dir"] == tmp_path / "override"
    else:
        first, second = ctrl.ingest_pdf("form.pdf", preset)
    assert cropper.crop_document.call_args_list[0].kwargs["user_dir"] == tmp_path
    assert first.status == "needs_check"
    assert (first.field_statuses["past_dates"], first.field_statuses["custom"]) == ("needs_check", "needs_check")
    assert first.record.extra_fields == {"custom": ""}
    assert second.status == "registered_new" and second.record.extra_fields == {"custom": "42"}


@pytest.mark.parametrize("resume", [True, False])
def test_registration_between_serial_lookup_and_insert_is_preserved(repo, tmp_path, resume):
    repo.ensure_device(SERIAL)
    winner = replace(DEVICE, serial_no=SERIAL, model_code="OTHER")
    with SQLiteDeviceRepository(tmp_path / "devices.sqlite") as other:
        def register_during_read(crop):
            other.register_device(winner, [])
            return []

        vision = Mock()
        vision.read_past_dates.side_effect = register_during_read
        vision.read_field_crop.return_value = ("42", "auto")
        ctrl, cropper = pdf_controller(repo, vision, tmp_path)
        cropper.crop_document.return_value = cropper.crop_document.return_value[:1]
        result = (ctrl.ingest_page_with_serial("form.pdf", 0, SERIAL) if resume else ctrl.ingest_pdf("form.pdf")[0])
        assert result.status == "skipped_existing" and result.warnings == ()
        assert result.field_crops == {"serial_no": b"serial"} and result.field_statuses == {"serial_no": "auto"}
        assert repo.get_by_serial(SERIAL) == result.record == winner
        forced = ctrl.ingest_page_with_serial("form.pdf", 0, SERIAL, force_read=True)
        assert forced.status == "registered_new" and other.get_by_serial(SERIAL).model_code == "MODEL"


@pytest.mark.parametrize(("templates", "response"), [
    ([], screen(typo="4")), ([], dict(screen(), values=[])), ([], dict(screen(), unexpected=True)),
    ([PANEL], dict(screen(), unexpected=True)), ([PANEL], screen(typo="4")),
    ([PANEL], dict(screen(), screen_type="unknown", values=[])),
    ([PANEL], dict(screen(typo="4"), screen_type="unknown")),
])
def test_stage1_rejects_unadvertised_keys(templates, response):
    adapter = AdapterStage1Extractor(lambda req: response, policy=HarnessPolicy(max_retries=0))
    result, = adapter.extract_photos([photo(1)], templates)
    assert (result.status, result.error_reason) == ("failed", "ValueError")


@pytest.mark.parametrize("extra", ["top", "item", "legacy"])
def test_stage3_malformed_keys_never_pass(extra):
    valid = dict(slot="R1C1", decision="PASS", defect_type="none")
    malformed = dict(valid, slot="R1C2", reason_code="none")
    if extra == "legacy":
        del malformed["defect_type"]
    response = {"items": [valid, malformed]}
    if extra == "top":
        response["debug"] = True
    adapter = AdapterStage3QualityGate(lambda req: response, policy=HarnessPolicy(max_retries=0))
    verdicts = adapter.evaluate_sheets([sheet(1, "R1C1", "R1C2")])
    assert [v.verdict_code for v in verdicts.values()] == [
        "unverified" if extra == "top" else "pass", "unverified",
    ]


def test_stage1_provider_failure_and_out_of_range_subset_indices(repo, transport, photos):
    stage1 = Mock()
    stage1.extract_photos.side_effect = RuntimeError("provider went offline")
    session = make_controller(repo, transport, stage1=stage1).open_lcd_session(SERIAL, photos, auto_run=False)
    session.run_pipeline([2, 0])
    assert {(i, r.photo_index, r.status, r.error_reason) for i, r in session.stage1_by_photo.items()} == {
        (i, i, "failed", "RuntimeError") for i in (2, 0)
    }
    stage1.extract_photos.side_effect = None
    stage1.extract_photos.return_value = [Stage1Result(i, "unknown", status="unknown") for i in (0, -1, 2, True)]
    session.run_pipeline([2, 0])
    assert not session.excluded_photos and session.stage1_by_photo[0].status == "failed"
    assert not session.in_flight_photos and not session.can_finalize()


@pytest.mark.parametrize(("method", "code"), [
    ("slice_chunks", "OVERSIZED_FIELD_CHUNK"), ("extract_lcd_panel", "INVALID_IMAGE"),
])
def test_stage2_failure_is_per_photo_and_malformed_stage3_keeps_previews(repo, transport, photos, method, code):
    cpu = DefaultStage2CpuProcessor()
    original = getattr(cpu, method)

    def selective(photo, reading, *args, **kwargs):
        if reading.photo_index == 1:
            raise CropError(code, "synthetic bad crop")
        return original(photo, reading, *args, **kwargs)

    setattr(cpu, method, selective)
    ctrl = make_controller(repo, transport, stage2=cpu,
                           stage3=SimpleNamespace(evaluate_sheets=lambda sheets: []))
    ctrl.save_serial_template(SERIAL, PANEL)
    session = ctrl.open_lcd_session(SERIAL, photos)
    assert [session.stage1_by_photo[i].status for i in range(3)] == ["ok", "failed", "ok"]
    assert session.stage1_by_photo[1].error_reason == code
    assert set(session.preview_panel_by_photo) == {0, 2}
    items = session.active_items()
    assert len(items) == 4 and {item.photo_index for item in items} == {0, 2}
    assert all(item.gate_verdict == "unverified" and item.diag_png_bytes for item in items)


def test_pending_replay_validates_photos_and_raw_review(controller, repo, photos, tmp_path, transport):
    session = controller.open_lcd_session(SERIAL, photos[:1])
    approve_clear_fields(session)
    session.edit_field(0, "bam_mass", "0.81942")
    with pytest.raises(B3Error) as error:
        session.finalize_exam(photos[0] / "blocked.csv")
    assert error.value.code == "WRITE_FAILED"
    summary, = repo.list_lcd_exam_summaries()
    assert summary.values[-1] == "819" and summary.export_state == "export_pending"
    target = tmp_path / "retry.csv"
    retry = controller.open_lcd_session(SERIAL, photos[:1], session_uuid=session.session_uuid)
    approve_clear_fields(retry)
    retry.edit_field(0, "bam_mass", "0.81943")
    assert retry.can_finalize()
    with pytest.raises(DeviceDBError) as conflict:
        retry.finalize_exam(target)
    assert conflict.value.code == "SESSION_CONFLICT" and not target.exists()
    correction, = repo.list_human_corrections()
    assert correction.fixed_value == "0.81942"

    wrong = controller.open_lcd_session(SERIAL, photos[1:2], auto_run=False, session_uuid=session.session_uuid)
    transport.photos[1] = {"screen_type": "unknown", "text_top_direction": "top"}
    wrong.run_pipeline()
    with pytest.raises(ControllerError) as unresolved:
        wrong.finalize_exam(target)
    assert unresolved.value.code == "UNCONFIRMED_VALUES" and not target.exists()
    transport.photos[1] = screen(flow="1.2", bam_mass="0.810")
    wrong.run_pipeline([0])
    approve_clear_fields(wrong)
    wrong.edit_field(0, "bam_mass", "0.81942")
    with pytest.raises(DeviceDBError) as conflict:
        wrong.finalize_exam(target)
    assert conflict.value.code == "SESSION_CONFLICT" and repo.list_lcd_exam_summaries() == [summary]
    recovery = controller.open_lcd_session(SERIAL, [], auto_run=False, session_uuid=session.session_uuid)
    assert recovery.finalize_exam(target) == target and target.is_file()


@pytest.mark.parametrize("change", ["regex", "remove_field", "delete_template"])
def test_external_template_change_invalidates_review(controller, photos, tmp_path, change):
    session = controller.open_lcd_session(SERIAL, photos[:1], review_mode="ai_assisted")
    assert session.confirm_all_auto() == 0
    with SQLiteDeviceRepository(tmp_path / "devices.sqlite") as other:
        if change == "delete_template":
            other.delete_serial_template(SERIAL, PANEL.template_key)
        else:
            fields = (FLOW,) if change == "remove_field" else (FLOW, replace(MASS, format_regex=r"\d+"))
            assert other.upsert_serial_template(SERIAL, replace(PANEL, fields=fields)).revision == (
                2 if change == "remove_field" else 1)
    assert session.confirm_all_auto() == 0 and not session.can_finalize()
    if change == "regex":
        flow, mass = session.active_items()
        assert flow.review_action == "auto_confirmed"
        assert (mass.status, mass.review_action) == ("needs_check", "pending")
        session.edit_field(0, "bam_mass", "2", template_revision=1)
        assert session.can_finalize()
        return
    if change == "remove_field":
        assert [item.field_key for item in session.active_items()] == ["flow"]
        assert session.photo_review_statuses()[0]["status"] == "failed"
        return
    assert not session.active_items()
    with pytest.raises(ControllerError) as stale:
        session.edit_field(0, "bam_mass", "2", template_revision=1)
    assert stale.value.code == "STALE_REVIEW_ITEM"


def test_template_rule_identity_and_metadata(repo):
    current = repo.upsert_serial_template(SERIAL, PANEL)
    fields = (replace(FLOW, label="updated", caution_count=1), MASS)
    current = repo.upsert_serial_template(SERIAL, replace(current, fields=fields))
    assert current.revision == 1
    for change in ({"convert": "x1000"}, {"export_csv": False}, {"export_order": 20}):
        changed = replace(current.fields[0], **change)
        updated = repo.upsert_serial_template(SERIAL, replace(current, fields=(changed, MASS)))
        assert updated.revision == current.revision
        current = updated
    reversed_fields = replace(current, fields=current.fields[::-1])
    assert repo.upsert_serial_template(SERIAL, reversed_fields).revision == current.revision + 1


@pytest.mark.parametrize("action", ["auto_confirmed", "edited", "force_approved"])
@pytest.mark.parametrize("change", ["regex", "removed"])
def test_finalize_rechecks_current_field_without_revision_bump(controller, transport, photos, tmp_path, action, change):
    if action == "force_approved":
        transport.defects["R1C2"] = "blur_smear"
    session = controller.open_lcd_session(SERIAL, photos[:1], review_mode="ai_assisted")
    if action == "edited":
        session.edit_field(0, "bam_mass", "0.9")
    elif action == "force_approved":
        session.approve_field(0, "bam_mass")
    session.confirm_all_auto()
    assert session.can_finalize()
    assert session.active_items()[1].review_action == action
    with SQLiteDeviceRepository(tmp_path / "devices.sqlite") as other:
        fields = (FLOW,) if change == "removed" else (FLOW, replace(MASS, format_regex=r"\d+"))
        updated = other.upsert_serial_template(SERIAL, replace(PANEL, fields=fields), bump_revision_on_change=False)
        assert updated.revision == PANEL.revision
        target = tmp_path / "stale.csv"
        with pytest.raises(DeviceDBError) as stale:
            session.finalize_exam(target)
        assert stale.value.code == "STALE_REVIEW_ITEM"
        assert not target.exists() and not other.list_lcd_exam_summaries() and not other.list_human_corrections()


def test_crop_error_preserves_review_and_publishes_other_photo(controller, photos, monkeypatch):
    session = controller.open_lcd_session(SERIAL, photos[:2], auto_run=False)
    session.run_pipeline([0])
    assert approve_clear_fields(session) == 2
    before = session.active_items()
    crop = session._stage2.slice_chunks

    def selective(photo, reading, template):
        if reading.photo_index == 0:
            raise CropError("INVALID_IMAGE", "failed to re-read")
        return crop(photo, reading, template)

    monkeypatch.setattr(session._stage2, "slice_chunks", selective)
    with pytest.raises(CropError) as failure:
        session.run_pipeline()
    assert failure.value.code == "INVALID_IMAGE" and not session.in_flight_photos
    assert [item for item in session.active_items() if item.photo_index == 0] == before
    assert approve_clear_fields(session) == 2 and not session.can_finalize()
    assert session.photo_review_statuses()[0]["status"] == "failed"
    monkeypatch.setattr(session._stage2, "slice_chunks", crop)
    session.run_pipeline([0])
    assert session.can_finalize()


def test_session_input_errors_preserve_review(controller, photos):
    session = controller.open_lcd_session(SERIAL, photos[:1])
    before = session.active_items()
    for invalid in (None, True, [], "\ud800"):
        for operation in (
            lambda: session.approve_field(0, invalid), lambda: session.edit_field(0, "flow", invalid),
            lambda: session.exclude_photo(0, invalid), lambda: session.exclude_field(0, "flow", invalid),
            lambda: session.assign_template_and_reread(0, invalid), lambda: session.delete_template(invalid),
        ):
            with pytest.raises(ControllerError):
                operation()
    for flag in (True, False):
        for key in ("expected_generation", "template_revision"):
            with pytest.raises(ControllerError) as error:
                session.approve_field(0, "flow", **{key: flag})
            assert error.value.code == "STALE_REVIEW_ITEM"
    assert session.active_items() == before
    session.templates[PANEL.template_key] = replace(PANEL, fields=(FLOW,))
    with pytest.raises(ControllerError) as error:
        session.edit_field(0, "bam_mass", "1")
    assert error.value.code == "STALE_REVIEW_ITEM"


def test_serial_and_uuid_validation_precedes_io(controller, repo, tmp_path):
    for invalid in (True, [], " ", "\ud800"):
        with pytest.raises(ControllerError) as error:
            controller.open_lcd_session(SERIAL, [], session_uuid=invalid)
        assert error.value.code == "INVALID_SESSION_UUID"
    for invalid in (True, [], None, " ", "\ud800"):
        with pytest.raises(ControllerError) as error:
            controller.open_lcd_session(invalid, [])
        assert error.value.code == "INVALID_SERIAL"
        with pytest.raises(ControllerError) as error:
            controller.ingest_page_with_serial("unused.pdf", 0, invalid)
        assert error.value.code == "INVALID_SERIAL"
    ctrl, _ = pdf_controller(repo, Mock(), tmp_path, serial="\ud800")
    with pytest.raises(ControllerError) as error:
        ctrl.ingest_pdf("unused.pdf")
    assert error.value.code == "INVALID_SERIAL"


def test_db_text_and_integer_validation(repo):
    bad = "\udfff"
    chunk = replace(CHUNK, gate_verdict="pass")
    for operation in (
        lambda: repo.ensure_device(bad), lambda: repo.ensure_device(SERIAL, default_model_code=bad),
        lambda: repo.register_device(replace(DEVICE, maker=bad), []),
        lambda: repo.register_device(replace(DEVICE, extra_fields={bad: "x"}), []),
        lambda: repo.update_serial(SERIAL, bad), lambda: repo.update_serial(bad, SERIAL),
        lambda: repo.upsert_serial_template(bad, PANEL),
        lambda: repo.upsert_serial_template(SERIAL, replace(PANEL, fields=(replace(FLOW, label=bad),))),
        lambda: finalize(repo, chunks=[replace(chunk, final_value=bad)]),
        lambda: finalize(repo, chunks=[chunk], sha256_by_name={bad: "hash"}),
        lambda: finalize(repo, chunks=[chunk], session_uuid=bad),
        lambda: finalize(repo, chunks=[chunk], session_uuid=True),
    ):
        with pytest.raises(DeviceDBError):
            operation()
    for invalid in (True, 2**80, None):
        for lookup in (repo.get_chunk_png, repo.list_exam_chunks_metadata):
            with pytest.raises(DeviceDBError):
                lookup(invalid)
    for change in ({"canon_w": 1}, {"canon_h": 4097}, {"revision": 0}, {"revision": True}, {"revision": 2**80}):
        with pytest.raises(DeviceDBError) as error:
            repo.upsert_serial_template(SERIAL, replace(PANEL, **change))
        assert error.value.code == "INVALID_TEMPLATE"
    assert not repo.search("") and not repo.list_lcd_exam_summaries()


def test_chunk_validation_and_replay_review_metadata(repo):
    chunk = replace(CHUNK, gate_verdict="fail_blur_smear")
    for invalid in ([chunk, chunk], [replace(chunk, gate_verdict="invalid")], [replace(chunk, gate_verdict=[])],
                    [replace(chunk, photo_index=True)], [replace(chunk, template_revision=2**80)]):
        with pytest.raises(DeviceDBError) as error:
            finalize(repo, chunks=invalid)
        assert error.value.code == "INVALID_CHUNK_READING" and not repo.list_lcd_exam_summaries()
    log_id = finalize(repo, chunks=[chunk])[0]
    assert finalize(repo, chunks=[chunk])[0] == log_id
    for change in ({"review_action": "force_approved"}, {"exclude_reason": "changed"}):
        with pytest.raises(DeviceDBError) as error:
            finalize(repo, chunks=[replace(chunk, **change)])
        assert error.value.code == "SESSION_CONFLICT"


@pytest.mark.parametrize("defect", [code for code in get_args(DefectType) if code != "none"])
def test_stage3_defects_can_be_reviewed_and_saved(controller, repo, transport, photos, tmp_path, defect):
    expected = f"fail_{defect}"
    assert expected in get_args(GateVerdictCode)
    transport.gate.side_effect = lambda req: {
        "items": [dict(slot=slot, decision="FAIL", defect_type=defect) for slot in slots(req)]
    }
    session = controller.open_lcd_session(SERIAL, photos[:1])
    assert approve_clear_fields(session) == 0
    for item in session.active_items():
        assert item.gate_verdict == expected
        session.approve_field(0, item.field_key)
    session.finalize_exam(tmp_path / "approved.csv")
    log, = repo.list_lcd_exam_summaries(SERIAL)
    assert [c["gate_verdict"] for c in repo.list_exam_chunks_metadata(log.exam_log_id)] == [expected, expected]


def test_verdict_migration_preserves_historical_corrections_and_ids(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite"
    legacy_check = ("CHECK (gate_verdict IN ('pass','fail_ghost_or_blur','fail_glare_or_clip',"
                    "'fail_blank_or_noise','fail_format','unverified'))")
    schema = tuple(re.sub(r"CHECK \(gate_verdict IN \([^)]*\)\)", legacy_check, sql)
                   for sql in repository._LCD_SCHEMA)
    with monkeypatch.context() as patch:
        patch.setattr(repository, "_LCD_SCHEMA", schema)
        # Build an empty database with the previous CHECK constraint.
        with SQLiteDeviceRepository(path):
            pass
    # Populate without reopening through the migration entry point.
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE exam_chunk_readings DROP COLUMN review_source")
        db.execute("""INSERT INTO devices(serial_no, model_code, device_name, maker, approval_no, approval_date,
                      acquisition_date, created_at, updated_at) VALUES ('old', '', '', '', '', '', '', '', '')""")
        db.execute("""INSERT INTO exam_logs(device_id, exam_date, photo_first, values_json, sha256_json, created_at)
                      VALUES (1, '2024-02-29', 'old.png', '["1"]', '{}', '')""")
        db.execute("""INSERT INTO exam_chunk_readings VALUES
                      (5, 1, 1, 0, 'panel', 1, 'flow', ?, '[0,0,1,1]', 0, 'fail_ghost_or_blur',
                       '2', '1', 'edited', '', ?)""", ("a" * 64, CHUNK.chunk_png_bytes))
        db.execute("INSERT INTO human_corrections VALUES (7, 5, '2', '1', 'fail_ghost_or_blur', '')")
        db.execute("UPDATE sqlite_sequence SET seq=100 WHERE name='exam_chunk_readings'")
    db.close()
    with SQLiteDeviceRepository(path) as migrated:
        assert migrated.get_chunk_png(5) == CHUNK.chunk_png_bytes
        assert migrated.list_exam_chunks_metadata(1)[0]["review_source"] is None
        correction, = migrated.list_human_corrections()
        assert (correction.id, correction.chunk_reading_id, correction.gate_verdict) == (7, 5, "fail_ghost_or_blur")
        log_id, _, _ = finalize(migrated, chunks=[replace(CHUNK, gate_verdict="fail_blur_smear")])
        new, = migrated.list_exam_chunks_metadata(log_id)
        assert new["id"] == 101 and new["gate_verdict"] == "fail_blur_smear"
        assert not migrated._db.execute("PRAGMA foreign_key_check").fetchall()


def test_sqlite_errors_translated_and_domain_errors_preserved(tmp_path, repo):
    corrupt = tmp_path / "bad.sqlite"
    corrupt.write_bytes(b"this is not a SQLite database" * 20)
    for path in (tmp_path, corrupt):
        with pytest.raises(DeviceDBError) as error:
            SQLiteDeviceRepository(path)
        assert error.value.code == "DB_ERROR" and isinstance(error.value.__cause__, sqlite3.Error)
    repo.ensure_device("first")
    repo.ensure_device("second")
    with pytest.raises(DeviceDBError) as duplicate:
        repo.update_serial("first", "second")
    assert duplicate.value.code == "DUPLICATE_SERIAL"
    with pytest.raises(DeviceDBError) as missing:
        repo.get_chunk_png(23)
    assert missing.value.code == "CHUNK_NOT_FOUND"
    repo._db.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON devices BEGIN SELECT RAISE(ABORT,'test'); END")
    with pytest.raises(DeviceDBError) as integrity:
        repo.update_serial("first", "updated")
    assert integrity.value.code == "DB_ERROR" and isinstance(integrity.value.__cause__, sqlite3.IntegrityError)
    repo._db.execute("DROP TABLE serial_templates")
    with pytest.raises(DeviceDBError) as query:
        repo.list_serial_templates(SERIAL)
    assert query.value.code == "DB_ERROR" and isinstance(query.value.__cause__, sqlite3.OperationalError)
    repo.close()
    with pytest.raises(DeviceDBError) as closed:
        repo.exists(SERIAL)
    assert closed.value.code == "DB_ERROR" and isinstance(closed.value.__cause__, sqlite3.ProgrammingError)
