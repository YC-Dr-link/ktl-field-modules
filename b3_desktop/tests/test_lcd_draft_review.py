import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from b3_cropper.contracts import B3Error
from b3_device_db import SQLiteDeviceRepository
from b3_cropper.lcd_processor import DefaultStage2CpuProcessor
from test_lcd_pipeline_e2e import PANEL, SERIAL, Transports, csv_row, make_controller, screen


def _photos(make_photo):
    return [make_photo(f"2026120611000{i}.png", size=(240 + i, 160)) for i in range(2)]


def test_manual_draft_survives_disconnect_and_keeps_exact_evidence(make_photo, tmp_path):
    db = tmp_path / "inspection.db"
    paths = _photos(make_photo)
    transport = Transports()
    transport.photos = {0: screen(flow="11", bam_mass="0.100"),
                        1: dict(screen_type="unknown", text_top_direction="top")}
    with SQLiteDeviceRepository(db) as repo:
        ctrl = make_controller(repo, transport)
        ctrl.save_serial_template(SERIAL, PANEL)
        session = ctrl.open_lcd_session(SERIAL, paths[::-1])
        session_id = session.session_uuid
        assert session.review_mode == "manual"
        assert session.confirm_all_auto() == 0
        session.approve_field(0, "flow")
        session.edit_field(0, "bam_mass", "0.110")
        original = session.active_items()
        assert original[1].ai_raw_value == "0.100" and original[1].chunk_png_bytes
        statuses = session.photo_review_statuses()
        assert [s["status"] for s in statuses] == ["ready", "needs_template"]
        with pytest.raises(B3Error, match="2"):
            session.finalize_exam(tmp_path / "unfinished.csv")
        assert not (tmp_path / "unfinished.csv").exists()
        assert not ctrl.list_lcd_exam_summaries()
        assert ctrl.list_lcd_drafts()[0]["session_uuid"] == session_id
    for path in paths:
        path.unlink()  # Simulate disconnecting the tablet.
    transport.locate.reset_mock()
    with SQLiteDeviceRepository(db) as repo:
        ctrl = make_controller(repo, transport)
        session = ctrl.open_lcd_session(SERIAL, [], session_uuid=session_id, auto_run=False)
        transport.locate.assert_not_called()
        assert session.active_items() == original
        assert session.photo_review_statuses() == statuses
        session.exclude_photo(1, "스티커")
    with SQLiteDeviceRepository(db) as repo:
        ctrl = make_controller(repo, transport)
        session = ctrl.open_lcd_session(SERIAL, [], session_uuid=session_id, auto_run=False)
        assert session.excluded_photos == {1: "스티커"} and session.can_finalize()
        path = session.finalize_exam(tmp_path / "finished.csv")
        assert csv_row(path)[5:] == ["11", "110"]
        assert ctrl.list_lcd_drafts() == []
        log, = ctrl.list_lcd_exam_summaries()
        rows = ctrl.list_exam_chunks_metadata(log["exam_log_id"])
        assert {r["review_source"] for r in rows} == {"human_approved", "human_edited"}
    with closing(sqlite3.connect(db)) as con:
        snapshot = json.loads(con.execute("SELECT export_snapshot_json FROM exam_logs").fetchone()[0])
        assert snapshot["review_mode"] == "manual"
        assert snapshot["excluded_photos"] == {"1": "스티커"}


def test_ai_assisted_draft_and_stale_window(make_photo, tmp_path):
    db = tmp_path / "two-windows.db"
    transport = Transports()
    transport.photos[0] = screen(flow="12", bam_mass="0.12")
    transport.defects["R1C2"] = "blur_smear"
    with SQLiteDeviceRepository(db) as repo, SQLiteDeviceRepository(db) as other:
        ctrl = make_controller(repo, transport)
        ctrl.save_serial_template(SERIAL, PANEL)
        session = ctrl.open_lcd_session(SERIAL, _photos(make_photo)[:1], review_mode="ai_assisted")
        assert [i.review_action for i in session.active_items()] == ["auto_confirmed", "pending"]
        old = make_controller(other, transport).open_lcd_session(
            SERIAL, [], session_uuid=session.session_uuid, auto_run=False,
        )
        assert old.review_mode == "ai_assisted"
        before = old.active_items()
        session.edit_field(0, "bam_mass", "0.121")
        with pytest.raises(B3Error) as stale:
            old.edit_field(0, "bam_mass", "0.999")
        assert stale.value.code == "DRAFT_CONFLICT"
        assert old.active_items() == before
        assert not old.can_finalize()
        session.finalize_exam(tmp_path / "ai.csv")
        with pytest.raises(B3Error):
            old.finalize_exam(tmp_path / "stale.csv")
        assert not (tmp_path / "stale.csv").exists()
        log, = ctrl.list_lcd_exam_summaries()
        rows = ctrl.list_exam_chunks_metadata(log["exam_log_id"])
        assert {r["review_source"] for r in rows} == {"ai_auto", "human_edited"}


def test_missing_required_chunk_blocks_both_display_and_export(make_photo, tmp_path):
    class PartialCropper(DefaultStage2CpuProcessor):
        def slice_chunks(self, photo, stage1, template):
            return super().slice_chunks(photo, stage1, template)[:1]

    transport = Transports()
    transport.photos[0] = screen(flow="12", bam_mass="0.12")
    with SQLiteDeviceRepository(tmp_path / "partial.db") as repo:
        ctrl = make_controller(repo, transport, stage2=PartialCropper())
        ctrl.save_serial_template(SERIAL, PANEL)
        s = ctrl.open_lcd_session(SERIAL, _photos(make_photo)[:1], review_mode="ai_assisted")
        row, = s.photo_review_statuses()
        assert row["status"] == "needs_review" and row["field_keys"] == ["bam_mass"]
        assert not s.can_finalize()
        with pytest.raises(B3Error, match="bam_mass"):
            s.finalize_exam(out_path=tmp_path / "partial.csv")
        assert not (tmp_path / "partial.csv").exists()
        assert len(ctrl.list_lcd_drafts()) == 1


def test_register_unknown_after_reopen_without_originals(make_photo, tmp_path):
    paths = _photos(make_photo)
    transport = Transports()
    transport.photos = {0: screen(flow="11", bam_mass="0.100"),
                        1: dict(screen_type="unknown", text_top_direction="top")}
    with SQLiteDeviceRepository(tmp_path / "reopen.db") as repo:
        ctrl = make_controller(repo, transport)
        ctrl.save_serial_template(SERIAL, PANEL)
        s = ctrl.open_lcd_session(SERIAL, paths)
        s.approve_field(0, "flow")
        s.edit_field(0, "bam_mass", "0.110")
        reviewed = s.active_items()
        uuid = s.session_uuid
    for path in paths:
        path.unlink()
    pressure = replace(PANEL, template_key="pressure")
    with SQLiteDeviceRepository(tmp_path / "reopen.db") as repo:
        ctrl = make_controller(repo, transport)
        s = ctrl.open_lcd_session(SERIAL, [], session_uuid=uuid, auto_run=False)
        assert s.preview_lcd_panel(1) == s.batch.screens[1].clean_png_bytes
        transport.photos[1] = screen(pressure, flow="22", bam_mass="0.2")
        s.save_template_and_reread(pressure, photo_indices=[1])
        assert s.active_items()[:2] == reviewed
        for field in pressure.fields:
            s.approve_field(1, field.field_key)
        assert csv_row(s.finalize_exam(tmp_path / "ready.csv"))[5:] == ["11", "110", "22", "200"]


def test_padded_uuid_resumes_new_and_legacy_drafts(make_photo, tmp_path):
    with SQLiteDeviceRepository(tmp_path / "uuid.db") as repo:
        ctrl = make_controller(repo, Transports())
        s = ctrl.open_lcd_session(SERIAL, _photos(make_photo), session_uuid="  padded\t", auto_run=False)
        key = ctrl.list_lcd_drafts()[0]["session_uuid"]
        version, payload, _ = repo.load_lcd_draft(SERIAL, key)
        assert key == s.session_uuid == json.loads(payload)["session_uuid"] == "padded"
        assert ctrl.open_lcd_session(SERIAL, [], session_uuid=key, auto_run=False).batch == s.batch
        legacy = dict(json.loads(payload), session_uuid="  padded\t")
        repo.save_lcd_draft(SERIAL, key, version, json.dumps(legacy), {})
        reopened = ctrl.open_lcd_session(SERIAL, [], session_uuid=key, auto_run=False)
        assert reopened.batch == s.batch
        reopened.exclude_photo(1, "duplicate")
        assert json.loads(repo.load_lcd_draft(SERIAL, key)[1])["session_uuid"] == key
        legacy["session_uuid"] = "different"
        version = repo.load_lcd_draft(SERIAL, key)[0]
        repo.save_lcd_draft(SERIAL, key, version, json.dumps(legacy), {})
        with pytest.raises(B3Error) as error:
            ctrl.open_lcd_session(SERIAL, [], session_uuid=key, auto_run=False)
        assert error.value.code == "SESSION_CONFLICT"


@pytest.mark.parametrize("operation", ["approve", "edit", "exclude_field", "exclude_photo", "reread"])
def test_failed_checkpoint_restores_review_and_allows_retry(operation, make_photo, tmp_path, monkeypatch):
    transport = Transports()
    transport.photos[0] = screen(flow="11", bam_mass="0.100")
    with SQLiteDeviceRepository(tmp_path / "rollback.db") as repo:
        ctrl = make_controller(repo, transport)
        ctrl.save_serial_template(SERIAL, PANEL)
        session = ctrl.open_lcd_session(SERIAL, _photos(make_photo)[:1])
        session.approve_field(0, "flow")
        before = session.active_items()
        status = session.photo_review_statuses()
        generation = session.photo_generation.copy()
        persisted = repo.load_lcd_draft(SERIAL, session.session_uuid)
        transport.photos[0] = screen(flow="22", bam_mass="0.222")
        mutate = {
            "approve": lambda: session.approve_field(0, "bam_mass"),
            "edit": lambda: session.edit_field(0, "bam_mass", "0.202"),
            "exclude_field": lambda: session.exclude_field(0, "bam_mass", "missing"),
            "exclude_photo": lambda: session.exclude_photo(0, "duplicate"),
            "reread": session.run_pipeline,
        }[operation]

        def fail(*args):
            raise OSError("checkpoint unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(repo, "save_lcd_draft", fail)
            with pytest.raises(OSError, match="checkpoint unavailable"):
                mutate()
        assert session.active_items() == before and session.photo_review_statuses() == status
        assert session.photo_generation == generation and not session.in_flight_photos
        assert session.superseded_reviews() == () and session.excluded_photos == {}
        assert not session.can_finalize()
        assert repo.load_lcd_draft(SERIAL, session.session_uuid) == persisted
        mutate()
        assert repo.load_lcd_draft(SERIAL, session.session_uuid)[0] == persisted[0] + 1
        if operation in ("approve", "edit"):
            assert session.can_finalize()


def test_rename_resume_and_discard_draft(make_photo, tmp_path):
    with SQLiteDeviceRepository(tmp_path / "rename.db") as repo:
        ctrl = make_controller(repo, Transports())
        repo.ensure_device(SERIAL)
        paths = _photos(make_photo)
        draft = ctrl.open_lcd_session(SERIAL, paths, auto_run=False)
        other = ctrl.open_lcd_session("OTHER", paths, auto_run=False)
        key = draft.session_uuid
        ctrl.update_serial(SERIAL, " RENAMED ")
        assert ctrl.list_lcd_drafts(SERIAL) == []
        assert [row["session_uuid"] for row in ctrl.list_lcd_drafts("RENAMED")] == [key]
        resumed = ctrl.open_lcd_session("RENAMED", [], session_uuid=key, auto_run=False)
        assert resumed.batch == draft.batch
        with pytest.raises(B3Error) as stale:
            draft.exclude_photo(0, "wrong owner")
        assert stale.value.code == "DRAFT_CONFLICT"
        resumed.exclude_photo(1, "duplicate")
        assert ctrl.delete_lcd_draft(" " + key) is True
        assert ctrl.delete_lcd_draft(key) is False
        assert repo.load_lcd_draft("RENAMED", key) is None
        assert not repo._db.execute("SELECT 1 FROM lcd_draft_blobs WHERE session_uuid=?", (key,)).fetchone()
        assert repo.load_lcd_draft("OTHER", other.session_uuid)[2]
        with pytest.raises(B3Error) as deleted:
            resumed.exclude_photo(0, "obsolete")
        assert deleted.value.code == "DRAFT_CONFLICT"
