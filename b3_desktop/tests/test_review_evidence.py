"""Preserve human evidence across failed reads and template edits."""

from dataclasses import replace
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import pytest

from b3_cropper.contracts import B3Error
from b3_device_db import SQLiteDeviceRepository
from test_lcd_pipeline_e2e import PANEL, SERIAL, Transports, csv_row, make_controller, screen


def ready(make_photo, db, count=1):
    tr = Transports()
    paths = [make_photo(f"2026120610000{i}.png", size=(240 + i, 160)) for i in range(count)]
    tr.photos = {i: screen(flow="11", bam_mass="0.100") for i in range(count)}
    controller = make_controller(db, tr)
    controller.save_serial_template(SERIAL, PANEL)
    session = controller.open_lcd_session(SERIAL, paths, review_mode="ai_assisted")
    return controller, tr, session


def edited_flow(session, index=0):
    return next(item for item in session.active_items() if item.photo_index == index and item.field_key == "flow")


@pytest.mark.parametrize("reply", [{}, {"screen_type": "unknown", "text_top_direction": "top"}, "partial"])
def test_failed_repeat_retains_human_value_after_restart(tmp_path, make_photo, reply):
    path = tmp_path / "exam.db"
    with SQLiteDeviceRepository(path) as db:
        ctrl, tr, session = ready(make_photo, db, 2)
        saved = session.edit_field(0, "flow", "99")
        if reply == "partial":
            cut = session._stage2.slice_chunks
            session._stage2.slice_chunks = lambda image, reading, template: (
                cut(image, reading, template)[:1] if reading.photo_index == 0 else cut(image, reading, template))
        else:
            tr.photos[0] = reply
        tr.photos[1] = screen(flow="22", bam_mass="0.100")
        try:
            session.run_pipeline()
        except B3Error:
            pass  # A failed repeat can be surfaced while the other photo publishes.
        uuid = session.session_uuid
    with SQLiteDeviceRepository(path) as db:
        ctrl = make_controller(db, tr)
        session = ctrl.open_lcd_session(SERIAL, [], session_uuid=uuid, auto_run=False)
        assert edited_flow(session) == saved
        assert edited_flow(session, 1).ai_raw_value == "22"


def test_unrelated_field_label_preserves_final_csv_and_audit(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        saved = s.edit_field(0, "flow", "99")
        mass = replace(PANEL.fields[1], label="new display name")
        s.save_template_and_reread(replace(PANEL, fields=(PANEL.fields[0], mass)))
        assert edited_flow(s) == saved
        if not s.can_finalize():
            s.approve_field(0, mass.field_key)
        assert csv_row(s.finalize_exam(tmp_path / "done.csv"))[5:] == ["99", "100"]
        log, = ctrl.list_lcd_exam_summaries()
        actual = ctrl.list_exam_chunks_metadata(log["exam_log_id"])[0]
        assert (actual["ai_raw_value"], actual["final_value"], actual["review_source"]) == ("11", "99", "human_edited")
        assert ctrl.get_chunk_png(actual["id"]) == saved.chunk_png_bytes


@pytest.mark.parametrize("reopen", [False, True])
def test_moved_field_requires_fresh_crop_and_direct_review(tmp_path, make_photo, reopen):
    path = tmp_path / "exam.db"
    with SQLiteDeviceRepository(path) as db, SQLiteDeviceRepository(path) as other:
        ctrl, tr, s = ready(make_photo, db)
        old_flow = s.approve_field(0, "flow")
        s.edit_field(0, "bam_mass", "0.115")
        moved = replace(PANEL.fields[0], rel_box=(.8, .1, .98, .45))
        other.delete_serial_template(SERIAL, PANEL.template_key)
        fresh = other.upsert_serial_template(SERIAL, replace(PANEL, fields=(moved, PANEL.fields[1])))
        assert fresh.revision == PANEL.revision
        s.confirm_all_auto()
        if reopen:
            s = ctrl.open_lcd_session(SERIAL, [], session_uuid=s.session_uuid, auto_run=False)
        with pytest.raises(B3Error):
            s.finalize_exam(tmp_path / "stale.csv")
        assert not (tmp_path / "stale.csv").exists()
        tr.photos[0] = screen(flow="47", bam_mass="0.100")
        s.run_pipeline([0])
        s.confirm_all_auto()
        assert not s.can_finalize()
        s.approve_field(0, "flow")
        assert csv_row(s.finalize_exam(tmp_path / "updated.csv"))[5:] == ["47", "115"]
        log, = ctrl.list_lcd_exam_summaries()
        versions = ctrl.list_superseded_reviews(log["exam_log_id"])
        prior, = [r for r in versions if r["field_key"] == "flow"]
        assert prior["final_value"] == "11" and prior["review_source"] == "human_approved"
        assert ctrl.get_superseded_crop(prior["id"]) == old_flow.chunk_png_bytes


def test_deleting_unrelated_template_does_not_cancel_read(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        other = replace(PANEL, template_key="unused")
        ctrl.save_serial_template(SERIAL, other)
        s.confirm_all_auto()
        started, release = Event(), Event()
        extract = s._stage1.extract_photos
        def delayed(*args):
            results = extract(*args)
            started.set()
            assert release.wait(8)
            return results
        s._stage1.extract_photos = delayed
        tr.photos[0] = screen(flow="47", bam_mass="0.100")
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(s.run_pipeline, [0])
            try:
                assert started.wait(8)
                s.delete_template(other.template_key)
            finally:
                release.set()
            job.result(timeout=8)
        assert edited_flow(s).ai_raw_value == "47"


def test_gate_pass_after_detector_moves_needs_direct_review(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        tr.photos[0] = dict(screen(flow="34", bam_mass="0.100"), lcd_box_1000=[100, 250, 800, 950])
        s.run_pipeline()
        s.confirm_all_auto()
        assert not s.can_finalize()
        for item in s.active_items():
            assert item.review_action == "pending"
            s.approve_field(0, item.field_key)
        assert csv_row(s.finalize_exam(tmp_path / "result.csv"))[5:] == ["34", "100"]


def test_stale_editor_and_external_publication(tmp_path, make_photo):
    path = tmp_path / "exam.db"
    with SQLiteDeviceRepository(path) as db, SQLiteDeviceRepository(path) as other:
        ctrl, tr, s = ready(make_photo, db)
        token = s.issue_request_token()
        old_read = s.stage1_by_photo.copy()
        old_items = s.items.copy()
        other.delete_serial_template(SERIAL, PANEL.template_key)
        moved = replace(PANEL, fields=(replace(PANEL.fields[0], rel_box=(.5,.4,.9,.6)), PANEL.fields[1]))
        other.upsert_serial_template(SERIAL, moved)
        s.photo_review_statuses()  # The UI may poll status while its old editor stays open.
        with pytest.raises(B3Error) as stale:
            s.save_template_and_reread(replace(PANEL, fields=(PANEL.fields[0], replace(PANEL.fields[1], label="mass"))))
        assert stale.value.code == "STALE_TEMPLATE"
        s.confirm_all_auto()
        with pytest.raises(B3Error) as late:
            s.commit_pipeline_output(token, stage1_by_photo=old_read, preview_panel_by_photo={},
                                     excluded_photos={}, items=old_items)
        assert late.value.code == "STALE_REQUEST_TOKEN"
        assert not s.can_finalize()


def test_recreate_after_observed_deletion_with_new_field_key(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        s.edit_field(0, "flow", "99")
        ctrl.delete_serial_template(SERIAL, PANEL.template_key)
        assert s.photo_review_statuses()[0]["status"] == "needs_template"
        new = replace(PANEL.fields[0], field_key="right", rel_box=(.5,.4,.9,.6))
        template = ctrl.save_serial_template(SERIAL, replace(PANEL, fields=(new,)))
        tr.photos[0] = screen(template, right="47")
        s.run_pipeline()
        item, = s.active_items()
        assert item.field_key == "right" and item.review_action == "pending" and not s.can_finalize()
        s.approve_field(0, "right")
        assert csv_row(s.finalize_exam(tmp_path / "new.csv"))[5:] == ["47"]
        log, = ctrl.list_lcd_exam_summaries()
        assert ctrl.list_superseded_reviews(log["exam_log_id"])[0]["final_value"] == "99"


def test_external_token_survives_unrelated_template_delete(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        other = replace(PANEL, template_key="unused")
        ctrl.save_serial_template(SERIAL, other)
        s.confirm_all_auto()
        token = s.issue_request_token()
        s.delete_template(other.template_key)
        s.commit_pipeline_output(token, stage1_by_photo=s.stage1_by_photo.copy(),
                                 preview_panel_by_photo=s.preview_panel_by_photo.copy(),
                                 excluded_photos={}, items=s.items.copy())
        assert s.can_finalize()


def test_strict_repository_requires_reviewed_template(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        with pytest.raises(B3Error) as stale:
            db.finalize_lcd_exam(serial_no=SERIAL, session_uuid="fresh", exam_date="2026-12-06",
                                 photo_first=s.batch.photo_first, sha256_by_name=s.batch.sha256_by_name,
                                 chunks=s.active_items(), formatted_values=("11","100"), review_mode="ai_assisted")
        assert stale.value.code == "STALE_REVIEW_ITEM"
        assert not ctrl.list_lcd_exam_summaries()


def test_pending_export_retry_with_same_photos_keeps_frozen_row(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        with pytest.raises(B3Error) as blocked:
            # A file already exists at this path's parent.
            sentinel = tmp_path / "occupied"
            sentinel.write_text("existing", encoding="utf-8")
            s.finalize_exam(out_path=sentinel / "result.csv")
        assert blocked.value.code == "WRITE_FAILED"
        paths = [next(tmp_path.rglob(name)) for name in s.batch.sha256_by_name]
        retry = ctrl.open_lcd_session(SERIAL, paths, session_uuid=s.session_uuid, auto_run=False)
        assert not retry.stage1_by_photo
        row = csv_row(retry.finalize_exam(tmp_path / "retry.csv", prev_exam_override="different"))
        assert row[1] == "" and row[5:] == ["11", "100"]
        assert len(ctrl.list_lcd_exam_summaries()) == 1


def test_stale_delete_and_legacy_finalize_cannot_relabel_old_crop(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db)
        original = s.active_items()
        ctrl.delete_serial_template(SERIAL, PANEL.template_key)
        moved = replace(PANEL, fields=(replace(PANEL.fields[0], rel_box=(.5,.4,.9,.6)), PANEL.fields[1]))
        saved = ctrl.save_serial_template(SERIAL, moved)
        with pytest.raises(B3Error) as conflict:
            s.delete_template(PANEL.template_key)
        assert conflict.value.code == "STALE_TEMPLATE" and ctrl.list_serial_templates(SERIAL) == [saved]
        with pytest.raises(B3Error) as legacy:
            db.finalize_lcd_exam(serial_no=SERIAL, session_uuid="legacy", exam_date="2026-12-06",
                                 photo_first=s.batch.photo_first, sha256_by_name=s.batch.sha256_by_name,
                                 chunks=original, formatted_values=("11", "100"), expected_templates=(PANEL,))
        assert legacy.value.code == "STALE_REVIEW_ITEM" and not ctrl.list_lcd_exam_summaries()


def test_external_batch_publishes_current_photo_if_other_result_is_stale(tmp_path, make_photo):
    with SQLiteDeviceRepository(tmp_path / "exam.db") as db:
        ctrl, tr, s = ready(make_photo, db, 2)
        other = ctrl.save_serial_template(SERIAL, replace(PANEL, template_key="other"))
        tr.photos[1] = screen(other, flow="22", bam_mass="0.2")
        s.run_pipeline()
        tr.photos[0] = screen(flow="77", bam_mass="0.1")
        paths = [next(tmp_path.rglob(name)) for name in s.batch.sha256_by_name]
        receiver = ctrl.open_lcd_session(SERIAL, paths, auto_run=False)
        token = receiver.issue_request_token()
        ctrl.delete_serial_template(SERIAL, other.template_key)
        receiver.commit_pipeline_output(token, stage1_by_photo=s.stage1_by_photo.copy(),
                                        preview_panel_by_photo=s.preview_panel_by_photo.copy(),
                                        excluded_photos={}, items=s.items.copy())
        assert [v.photo_index for v in receiver.active_items()] == [0, 0]
        assert receiver.photo_review_statuses()[1]["status"] == "unread"
