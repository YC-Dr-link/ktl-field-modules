import pytest

from b3_device_db.repository import DatabaseError, SQLiteDeviceRepository


def test_correction_replay_and_previous_day(tmp_path):
    path = tmp_path / "synthetic.db"
    with SQLiteDeviceRepository(path) as repo:
        eid = repo.create_equipment("TAG")["equipment_id"]
        args = dict(request_key="draft", expected_version=0, state="draft", exam_date=None,
                    photos=["sha-a"], record_pages=[], results={"ocr": "1.23"})
        repo.save_inspection(eid, "first", **args)
        assert repo.find_equipment("TAG")["has_draft"]
        args.update(request_key="accept", expected_version=1, exam_date="2025-02-03", state="confirmed")
        repo.save_inspection(eid, "first", **args)
        repo.save_inspection(eid, "second", **dict(args, expected_version=0, request_key="other"))
        revised = dict(args, expected_version=2, request_key="fix", exam_date="2025-01-01")
        repo.save_inspection(eid, "first", **revised)
        assert repo.save_inspection(eid, "first", **args)["version"] == 2
        with pytest.raises(DatabaseError, match="Reload"):
            repo.save_inspection(eid, "first", **dict(args, request_key="late"))
    with SQLiteDeviceRepository(path) as repo:
        assert repo.inspection_version("first", 2)["exam_date"] == "2025-02-03"
        assert len(repo.equipment_inspections(eid)) == 2
        assert repo.previous_inspection(eid, "2025-02-03")["date"] == "2025-01-01"
        assert repo.find_equipment("TAG")["recent_exam_date"] == "2025-02-03"
        assert repo.previous_inspection(eid, None)["needs_exam_date"]


def test_revised_legacy_log_does_not_survive_as_old_previous_date(tmp_path):
    from test_lcd_db import SERIAL, finalize

    with SQLiteDeviceRepository(tmp_path / "db") as repo:
        log_id, _, _ = finalize(repo)
        device, = repo.search_equipment(SERIAL)
        eid = device["equipment_id"]
        assert repo.previous_inspection(eid, "2025-01-01")["date"] == "2024-02-29"
        repo.save_inspection(eid, "visit", expected_version=0, request_key="correct",
                             state="confirmed", exam_date="2024-02-01", photos=[], record_pages=[],
                             results={"b3_exam_log_id": log_id})
        assert repo.previous_inspection(eid, "2025-01-01")["date"] == "2024-02-01"
        assert repo.equipment_detail(eid)["recent_exam_date"] == "2024-02-01"
