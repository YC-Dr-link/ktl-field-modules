import json
import sqlite3
from dataclasses import asdict, replace

import pytest

from b3_cropper.contracts import (
    ChunkReviewItem, DeviceRecord, HumanCorrectionRecord, LcdExamSummaryRow, TemplateFieldSpec, TemplateSpec,
)
from b3_device_db import DatabaseError, SQLiteDeviceRepository


SERIAL = "SYNTH-LCD-A"
OTHER = "SYNTH-LCD-B"
FIELD = TemplateFieldSpec("reading", "합성 측정값", (0.0, 0.25, 1.0, 0.75))
TEMPLATE = TemplateSpec("synthetic-panel", fields=(FIELD,))
# Synthetic 1 x 88 grayscale PNG.
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d494844520000000100000058080000000011ffc26a"
    "0000000c49444154789c6360185a000000b0000147e61ea00000000049454e44ae426082"
)
CHUNK = ChunkReviewItem(
    photo_index=0, template_key=TEMPLATE.template_key, template_revision=1, field_key=FIELD.field_key,
    source_sha256="aB" * 32, lcd_box_ltrb=(2.0, 3.0, 12.0, 18.0), rot_cw=90,
    chunk_png_bytes=PNG, diag_png_bytes=b"synthetic-diagnostic", ai_raw_value="8", final_value="3",
    gate_verdict="fail_ghost_or_faded", review_action="edited",
)


def finalize(repo, **changes):
    args = dict(session_uuid="synthetic-session", serial_no=SERIAL, exam_date="2024-02-29",
                photo_first="synthetic.png", formatted_values=("3",),
                sha256_by_name={"synthetic.png": CHUNK.source_sha256}, chunks=(CHUNK,))
    return repo.finalize_lcd_exam(**(args | changes))


@pytest.fixture
def repo():
    with SQLiteDeviceRepository(":memory:") as repository:
        yield repository


def test_superseded_evidence_without_draft_is_atomic_and_idempotent(repo):
    prior = replace(CHUNK, final_value="5", chunk_png_bytes=b"prior crop")
    with pytest.raises(DatabaseError) as invalid:
        finalize(repo, superseded_reviews=(prior, replace(CHUNK, review_action="auto_confirmed")))
    assert invalid.value.code == "INVALID_REVIEW_HISTORY"
    assert not repo.list_lcd_exam_summaries()
    assert not repo.list_human_corrections()
    log, _, _ = finalize(repo, superseded_reviews=(prior,))
    assert finalize(repo, superseded_reviews=(prior,))[0] == log
    row, = repo.list_superseded_reviews(log)
    assert row["final_value"] == "5" and row["review_source"] == "human_edited"
    assert repo.get_superseded_crop(row["id"]) == b"prior crop"


@pytest.mark.parametrize("bad_id", [True, False, 0, -1, 1 << 63, -(1 << 63) - 1])
def test_superseded_queries_reject_invalid_ids(repo, bad_id):
    log, _, _ = finalize(repo, superseded_reviews=(CHUNK,))
    assert log == repo.list_superseded_reviews(log)[0]["id"] == 1
    assert repo.list_superseded_reviews(bad_id) == []
    assert repo.get_superseded_crop(bad_id) is None


def test_rename_rolls_back_device_if_draft_update_fails(repo):
    repo.ensure_device(SERIAL)
    repo.save_lcd_draft(SERIAL, "draft", 0, json.dumps(dict(serial_no=SERIAL, review_mode="manual")), {})
    repo._db.execute("""CREATE TRIGGER reject_rename BEFORE UPDATE ON lcd_drafts
                        BEGIN SELECT RAISE(ABORT, 'draft update failed'); END""")
    with pytest.raises(DatabaseError) as error:
        repo.update_serial(SERIAL, OTHER)
    assert error.value.code == "DB_ERROR"
    assert repo.get_device_id(SERIAL) is not None and repo.get_device_id(OTHER) is None
    assert repo.load_lcd_draft(SERIAL, "draft") is not None


def test_recreating_discarded_uuid_rejects_writes_from_old_window(repo):
    payload = json.dumps(dict(review_mode="manual"))
    old = repo.save_lcd_draft(SERIAL, "reused", 0, payload, {})
    assert repo.delete_lcd_draft("reused")
    assert not repo.delete_lcd_draft("reused")
    fresh = repo.save_lcd_draft(SERIAL, "reused", 0, payload, {})
    assert fresh > old
    with pytest.raises(DatabaseError) as stale:
        repo.save_lcd_draft(SERIAL, "reused", old, payload, {})
    assert stale.value.code == "DRAFT_CONFLICT"
    assert repo.load_lcd_draft(SERIAL, "reused") == (fresh, payload, {})


def test_migrate_populated_legacy_database(tmp_path):
    path = tmp_path / "synthetic-legacy.sqlite"
    db = sqlite3.connect(path)
    try:
        with db:
            db.executescript("""
                CREATE TABLE devices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, serial_no TEXT NOT NULL UNIQUE,
                    model_code TEXT NOT NULL, device_name TEXT NOT NULL, maker TEXT NOT NULL,
                    approval_no TEXT NOT NULL, approval_date TEXT NOT NULL, acquisition_date TEXT NOT NULL,
                    first_exam_date TEXT, last_exam_date TEXT, extra_fields_json TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE exam_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, device_id INTEGER NOT NULL REFERENCES devices(id),
                    exam_date TEXT NOT NULL, photo_first TEXT NOT NULL, values_json TEXT NOT NULL,
                    sha256_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)
            db.execute("""
                INSERT INTO devices VALUES (7, ?, 'SYNTH-MODEL', '', '', '', '', '',
                                           '2020-02-02', '2020-02-02', NULL, '2020-02-02', '2020-02-02')
            """, (SERIAL,))
            db.execute("""INSERT INTO exam_logs VALUES
                          (42, 7, '2020-02-02', 'synthetic-old.png', '["9"]', '{}', '2020-02-02')""")
    finally:
        db.close()

    with SQLiteDeviceRepository(path) as migrated:
        assert migrated.exists(SERIAL)
        assert migrated.get_device_id(SERIAL) == 7
        assert migrated._db.execute("SELECT export_snapshot_json FROM exam_logs WHERE id=42").fetchone()[0] is None
        assert migrated.list_lcd_exam_summaries() == [
            LcdExamSummaryRow(42, None, SERIAL, "2020-02-02", "synthetic-old.png", "exported", ("9",))]
        assert migrated._db.execute("SELECT edits_json FROM exam_logs WHERE id=42").fetchone()[0] == "[]"
        for day in ("2022-03-01", "2022-04-01"):
            migrated.record_exam(SERIAL, day, "synthetic.png", ["4"], {})
        exam_id, previous, _ = finalize(migrated)
        assert previous == "2022-04-01"
        migrated.ensure_device(OTHER)

    with SQLiteDeviceRepository(path) as reopened:
        assert reopened.exists(SERIAL) and not reopened.exists(OTHER)
        assert reopened.get_device_id(OTHER) is not None
        rows = reopened.list_lcd_exam_summaries()
        assert len(rows) == 4
        assert sum(row.session_uuid is None and row.export_state == "exported" for row in rows) == 3
        assert reopened._db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"), reopened._db:
            reopened._db.execute("""
                UPDATE exam_chunk_readings SET device_id=(SELECT id FROM devices WHERE serial_no=?)
                WHERE exam_log_id=?
            """, (OTHER, exam_id))
        assert reopened.list_human_corrections(SERIAL) == reopened.list_human_corrections()
        assert len(reopened.list_human_corrections(SERIAL)) == 1
        # LCD sessions from before the snapshot migration can still be replayed.
        with reopened._db:
            reopened._db.execute("UPDATE exam_logs SET session_uuid='synthetic-legacy' WHERE id=42")
        assert finalize(reopened, session_uuid="synthetic-legacy", exam_date="2020-02-02",
                        photo_first="synthetic-old.png", formatted_values=["9"], sha256_by_name={}, chunks=()) == (
            42, None, reopened.lookup_for_exam(SERIAL)[0])


def test_ensure_device_preserves_registration(repo):
    with pytest.raises(DatabaseError) as error:
        repo.ensure_device(" ")
    assert error.value.code == "INVALID_RECORD"
    stub = DeviceRecord(SERIAL, "UNREGISTERED", "", "", "", "", "")
    assert repo.get_device_id(SERIAL) is None
    assert repo.ensure_device(" " + SERIAL, default_model_code=" ") == stub
    stub_id = repo.get_device_id(" " + SERIAL)
    assert isinstance(stub_id, int)
    assert not repo.exists(SERIAL)
    assert repo.lookup_for_exam(SERIAL)[0] == stub
    assert repo.search(SERIAL) == [stub]
    assert repo.ensure_device(OTHER, default_model_code=" SYNTH-M ").model_code == "SYNTH-M"
    registered = repo.register_device(replace(stub, maker="합성제작소", extra_fields={"synthetic": "ok"}), ["2022-04-03"])
    assert repo.exists(" " + SERIAL)
    assert repo.get_device_id(SERIAL) == stub_id
    before = tuple(repo._db.execute("SELECT * FROM devices WHERE serial_no=?", (SERIAL,)).fetchone())
    assert repo.ensure_device(SERIAL, default_model_code="SYNTH-OTHER") == registered
    assert tuple(repo._db.execute("SELECT * FROM devices WHERE serial_no=?", (SERIAL,)).fetchone()) == before


def test_templates_revision_lifecycle_and_rename(repo):
    first = repo.upsert_serial_template(" " + SERIAL, replace(TEMPLATE, revision=-1, ref_flat_png=PNG))
    assert first == replace(TEMPLATE, revision=1, ref_flat_png=PNG)
    second = repo.upsert_serial_template(SERIAL, TemplateSpec("synthetic-second", fields=(FIELD,), revision=5))
    assert second.revision == 5
    assert repo.upsert_serial_template(SERIAL, TEMPLATE) == first
    assert repo.upsert_serial_template(OTHER, TEMPLATE) == TEMPLATE
    changed = replace(FIELD, rel_box=(0.1, 0.0, 0.9, 0.5))
    result = repo.upsert_serial_template(SERIAL, replace(TEMPLATE, fields=(changed,)))
    assert result == replace(first, revision=2, fields=(changed,))
    metadata = replace(changed, label="합성값", format_regex="[0-9]+", convert="x1000",
                       export_order=9, export_csv=False, caution_count=4)
    result = repo.upsert_serial_template(SERIAL, replace(result, fields=(metadata,), ref_flat_png=b"replacement"))
    assert result == replace(first, revision=2, fields=(metadata,), ref_flat_png=b"replacement")
    for revision, change in enumerate((
        {"panel_mode": "tft_inner_white"}, {"canon_w": 444}, {"canon_h": 222},
        {"fields": (replace(metadata, field_key="synthetic-new"),)},
    ), start=3):
        result = repo.upsert_serial_template(SERIAL, replace(result, **change))
        assert result.revision == revision
    locked = replace(result, canon_w=333)
    assert repo.upsert_serial_template(SERIAL, locked, bump_revision_on_change=False) == locked
    renamed = "SYNTH-RENAMED"
    repo.update_serial(SERIAL, renamed)
    assert repo.list_serial_templates(SERIAL) == []
    assert repo.list_serial_templates(" " + renamed) == [locked, second]
    repo.delete_serial_template(renamed, TEMPLATE.template_key)
    assert repo.list_serial_templates(renamed) == [second]
    assert repo.list_serial_templates(OTHER) == [TEMPLATE]
    with pytest.raises(DatabaseError) as error:
        repo.delete_serial_template(renamed, TEMPLATE.template_key)
    assert error.value.code == "TEMPLATE_NOT_FOUND"


@pytest.mark.parametrize("template", [
    None, replace(TEMPLATE, template_key=" "), replace(TEMPLATE, panel_mode="unused"),
    replace(TEMPLATE, canon_w=True), replace(TEMPLATE, canon_h=1), replace(TEMPLATE, canon_w=2.5),
    replace(TEMPLATE, ref_flat_png="bad"), replace(TEMPLATE, fields=(FIELD, FIELD)),
    replace(TEMPLATE, fields=(None,)),
] + [replace(TEMPLATE, fields=(replace(FIELD, **change),)) for change in (
    {"field_key": ""}, {"label": " "}, {"rel_box": (0, 1)}, {"rel_box": (0, 0, 2, 1)},
    {"rel_box": (0, 0.5, 1, 0.5)}, {"rel_box": (0.5, 0, 0.2, 1)}, {"rel_box": (0, 0, float("nan"), 1)},
    {"rel_box": (False, 0, 1, 1)}, {"format_regex": "["}, {"format_regex": None}, {"convert": "bad"},
    {"export_csv": 1}, {"export_order": True}, {"caution_count": -1}, {"caution_count": 1.5},
)])
def test_invalid_template_does_not_create_device(repo, template):
    with pytest.raises(DatabaseError) as error:
        repo.upsert_serial_template(SERIAL, template)
    assert error.value.code == "INVALID_TEMPLATE"
    assert repo.get_device_id(SERIAL) is None


@pytest.mark.parametrize("key", ["unknown", "  UnKnOwN  "])
def test_reserved_template_key(repo, key):
    with pytest.raises(DatabaseError) as error:
        repo.upsert_serial_template(SERIAL, replace(TEMPLATE, template_key=key))
    assert error.value.code == "INVALID_TEMPLATE"
    assert "예약된 양식 키(unknown)는 사용할 수 없음" in str(error.value)
    assert repo.get_device_id(SERIAL) is None


def test_stale_template_edit_keeps_caution_counts_by_field_key(repo):
    other_field = replace(FIELD, field_key="synthetic-other", caution_count=2)
    cached = repo.upsert_serial_template(SERIAL, replace(TEMPLATE, fields=(FIELD, other_field)))
    finalize(repo)
    fields = (replace(other_field, caution_count=5), replace(FIELD, label="합성 변경"))
    updated = repo.upsert_serial_template(SERIAL, replace(cached, fields=fields))
    assert updated == replace(cached, revision=cached.revision + 1,
                              fields=(fields[0], replace(fields[1], caution_count=1)))
    assert repo.list_serial_templates(SERIAL) == [updated]


def test_template_blank_serial(repo):
    with pytest.raises(DatabaseError) as error:
        repo.upsert_serial_template(" ", TEMPLATE)
    assert error.value.code == "INVALID_TEMPLATE"


def test_finalize_audit_retry_export_and_metadata(tmp_path):
    path = tmp_path / "synthetic-session.sqlite"
    fields = (FIELD, replace(FIELD, field_key="untouched", caution_count=7))
    with SQLiteDeviceRepository(path) as repo:
        repo.upsert_serial_template(SERIAL, replace(TEMPLATE, fields=fields))
        repo.upsert_serial_template(OTHER, TEMPLATE)
        repo.record_exam(SERIAL, "2023-01-04", "synthetic-old.png", [], {})
        snapshot = repo.register_device(replace(repo.lookup_for_exam(SERIAL)[0], maker="합성 제작사",
                                                extra_fields={"합성": "원본"}), [])
        chunks = (CHUNK, replace(CHUNK, photo_index=1, final_value=CHUNK.ai_raw_value),
                  replace(CHUNK, photo_index=2, review_action="force_approved"),
                  replace(CHUNK, photo_index=3, review_action="excluded", exclude_reason="synthetic glare"),
                  replace(CHUNK, photo_index=4, review_action="auto_confirmed", gate_verdict="pass"))
        exam_id, previous, saved = finalize(repo, chunks=chunks, serial_no=" " + SERIAL, session_uuid=" synthetic-session ")
        assert (previous, saved.first_exam_date, saved.last_exam_date) == ("2023-01-04", "2023-01-04", "2024-02-29")
        repo.register_device(replace(saved, maker="변경 제작사", extra_fields={}), [])

    with SQLiteDeviceRepository(path) as repo:
        assert finalize(repo, chunks=chunks) == (exam_id, previous, snapshot)
        with pytest.raises(DatabaseError) as error:
            finalize(repo, serial_no=OTHER)
        assert error.value.code == "SESSION_CONFLICT"

        def deny_chunk_blob(action, table, column, database, source):
            if action == sqlite3.SQLITE_READ and (table, column) == ("exam_chunk_readings", "chunk_png"):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        repo._db.set_authorizer(deny_chunk_blob)
        try:
            summary, legacy = repo.list_lcd_exam_summaries(" " + SERIAL)
            assert summary == LcdExamSummaryRow(exam_id, "synthetic-session", SERIAL, "2024-02-29",
                                                "synthetic.png", "export_pending", ("3",))
            assert "chunk_png" not in asdict(summary)
            assert legacy.session_uuid is None
            assert repo.list_lcd_exam_summaries(OTHER) == []
            metadata = repo.list_exam_chunks_metadata(exam_id)
            assert len(metadata) == 5
            assert metadata[0] == {
            "review_source": "human_edited",
                "id": metadata[0]["id"], "photo_index": 0, "template_key": CHUNK.template_key,
                "template_revision": 1, "field_key": FIELD.field_key, "gate_verdict": CHUNK.gate_verdict,
                "ai_raw_value": "8", "final_value": "3", "review_action": "edited", "exclude_reason": "",
                "rot_cw": 90, "lcd_box_ltrb_json": json.dumps(CHUNK.lcd_box_ltrb), "source_sha256": CHUNK.source_sha256,
            }
            correction, = repo.list_human_corrections(" " + SERIAL)
            assert repo.list_human_corrections() == [correction]
            assert repo.list_human_corrections(OTHER) == []
        finally:
            repo._db.set_authorizer(None)

        assert correction == HumanCorrectionRecord(correction.id, metadata[0]["id"], "8", "3",
                                                   CHUNK.gate_verdict, correction.created_at)
        assert repo.get_chunk_png(correction.chunk_reading_id) == PNG
        assert {r["name"] for r in repo._db.execute("PRAGMA table_info(human_corrections)")} == set(asdict(correction))
        audit = repo._db.execute("SELECT edits_json, created_at FROM exam_logs WHERE id=?", (exam_id,)).fetchone()
        assert audit["created_at"] == correction.created_at
        assert json.loads(audit["edits_json"]) == [
            {"photo_index": i, "old_value": "8", "new_value": v, "edited_at": audit["created_at"]}
            for i, v in [(0, "3"), (1, "8")]]
        assert repo.list_serial_templates(SERIAL)[0] == replace(TEMPLATE, fields=(replace(FIELD, caution_count=1), fields[1]))
        assert repo.list_serial_templates(OTHER) == [TEMPLATE]
        repo.mark_exam_exported(exam_id)
        _, previous, current = finalize(repo, session_uuid="synthetic-earlier", exam_date="2020-01-01", chunks=())
        assert (previous, current.first_exam_date, current.last_exam_date) == ("2024-02-29", "2020-01-01", "2024-02-29")
        assert finalize(repo, chunks=chunks) == (exam_id, snapshot.last_exam_date, snapshot)
        assert repo.list_lcd_exam_summaries()[0] == replace(summary, export_state="exported")


@pytest.mark.parametrize(("changes", "code"), [
    ({"review_action": "pending"}, "UNRESOLVED_CHUNKS"), ({"review_action": "bad"}, "UNRESOLVED_CHUNKS"),
    ({"review_action": "excluded", "exclude_reason": " "}, "MISSING_EXCLUDE_REASON"),
    ({"chunk_png_bytes": b""}, "INVALID_RECORD"), ({"chunk_png_bytes": "bad"}, "INVALID_RECORD"),
    ({"source_sha256": "z" * 64}, "INVALID_RECORD"), ({"source_sha256": "a" * 63}, "INVALID_RECORD"),
    ({"rot_cw": 45}, "INVALID_RECORD"), ({"rot_cw": False}, "INVALID_RECORD"),
    ({"lcd_box_ltrb": (1, 2, 3)}, "INVALID_RECORD"), ({"lcd_box_ltrb": (1, 2, 3, float("inf"))}, "INVALID_RECORD"),
])
def test_invalid_chunk_blocks_entire_exam(repo, changes, code):
    with pytest.raises(DatabaseError) as error:
        finalize(repo, chunks=(CHUNK, replace(CHUNK, photo_index=1, **changes)))
    assert error.value.code == code
    assert repo.list_lcd_exam_summaries() == repo.list_human_corrections() == []
    assert repo.get_device_id(SERIAL) is None


@pytest.mark.parametrize("changes", [
    {"exam_date": "2023-02-29"}, {"exam_date": "45678"}, {"exam_date": "2020-04"}, {"exam_date": "x2020-04-01"},
    {"session_uuid": " "}, {"serial_no": ""}, {"formatted_values": "3"}, {"formatted_values": [3]},
    *[{"formatted_values": ["3", bad]} for bad in ("", " \t", "3\n", "3\r4", "\r\n4", False)],
    {"sha256_by_name": {"synthetic.png": 3}},
])
def test_invalid_exam_header(repo, changes):
    with pytest.raises(DatabaseError) as error:
        finalize(repo, **changes)
    assert error.value.code == "INVALID_RECORD"
    assert repo.get_device_id(SERIAL) is None
    assert repo.list_lcd_exam_summaries() == []


def test_late_constraint_failure_rolls_back_and_allows_retry(repo):
    # Fail inside SQLite after the first correction has already been inserted.
    repo._db.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON exam_chunk_readings
                        WHEN NEW.photo_index=1 BEGIN SELECT RAISE(ABORT,'second chunk rejected'); END""")
    for existing in (False, True):
        if existing:
            repo.upsert_serial_template(SERIAL, TEMPLATE)
        with pytest.raises(DatabaseError, match="second chunk rejected") as error:
            finalize(repo, chunks=(CHUNK, replace(CHUNK, photo_index=1)))
        assert error.value.code == "DB_ERROR" and isinstance(error.value.__cause__, sqlite3.IntegrityError)
        assert (repo.get_device_id(SERIAL) is not None) == existing
        assert not repo.exists(SERIAL)
        assert repo.list_lcd_exam_summaries() == repo.list_human_corrections() == []
        assert repo._db.execute("SELECT count(*) FROM exam_chunk_readings").fetchone()[0] == 0
    assert repo.list_serial_templates(SERIAL) == [TEMPLATE]
    assert repo.ensure_device(SERIAL).last_exam_date is None
    exam_id, previous, _ = finalize(repo)
    assert previous is None
    assert len(repo.list_exam_chunks_metadata(exam_id)) == 1


def test_missing_ids_and_optional_stub(repo):
    for operation, code in (
        (lambda: finalize(repo, ensure_unregistered=False), "DEVICE_NOT_FOUND"),
        (lambda: repo.mark_exam_exported(999), "EXAM_LOG_NOT_FOUND"),
        (lambda: repo.get_chunk_png(999), "CHUNK_NOT_FOUND"),
    ):
        with pytest.raises(DatabaseError) as error:
            operation()
        assert error.value.code == code
    assert repo.list_exam_chunks_metadata(999) == []
    exam_id, previous, device = finalize(repo)
    assert device.model_code == "UNREGISTERED"
    assert previous is None
    repo.update_serial(SERIAL, OTHER)
    assert finalize(repo, serial_no=OTHER, ensure_unregistered=False) == (
        exam_id, None, replace(device, first_exam_date=None, last_exam_date=None))
    assert len(repo.list_human_corrections(OTHER)) == 1


@pytest.mark.parametrize("change", [
    {"formatted_values": ["4"]}, {"exam_date": "2024-03-01"}, {"photo_first": "synthetic-other.png"},
])
def test_session_replay_rejects_changed_export_inputs(repo, change):
    exam_id, _, _ = finalize(repo)
    with pytest.raises(DatabaseError) as error:
        finalize(repo, **change)
    assert error.value.code == "SESSION_CONFLICT"
    assert "동일 세션 UUID에 다른 판독 결과 확정 불가" in str(error.value)
    summary, = repo.list_lcd_exam_summaries()
    assert summary == LcdExamSummaryRow(exam_id, "synthetic-session", SERIAL, "2024-02-29",
                                        "synthetic.png", "export_pending", ("3",))
    assert len(repo.list_human_corrections()) == 1


def test_bound_device_id_survives_rename_and_serial_reuse(repo):
    stub = repo.ensure_device(SERIAL)
    device_id = repo.get_device_id(SERIAL)
    exam_id, _, _ = finalize(repo, serial_no=" " + SERIAL, expected_device_id=device_id)
    repo.update_serial(SERIAL, OTHER)
    for session in ("synthetic-session", "synthetic-new"):
        with pytest.raises(DatabaseError) as error:
            finalize(repo, expected_device_id=device_id, session_uuid=session)
        assert error.value.code == "DEVICE_SERIAL_CHANGED"
        assert "세션 중 기기 일련번호가 변경됨" in str(error.value)
        assert repo.get_device_id(SERIAL) is None
    with pytest.raises(DatabaseError) as error:
        finalize(repo, expected_device_id=-1)
    assert error.value.code == "DEVICE_SERIAL_CHANGED"
    assert repo.get_device_id(SERIAL) is None
    repo.ensure_device(SERIAL)
    with pytest.raises(DatabaseError) as error:
        finalize(repo, expected_device_id=device_id, session_uuid="synthetic-new")
    assert error.value.code == "DEVICE_SERIAL_CHANGED"
    with pytest.raises(DatabaseError) as error:
        finalize(repo, expected_device_id=repo.get_device_id(SERIAL))
    assert error.value.code == "SESSION_CONFLICT"
    assert finalize(repo, serial_no=OTHER, expected_device_id=device_id) == (exam_id, None, stub)
    assert len(repo.list_lcd_exam_summaries()) == 1


@pytest.mark.parametrize("date_column", ["approval_date", "first_approval_date"])
def test_duplicate_approval_number_conflicts_with_exact_model_and_date(repo, date_column):
    day = "2012-06-30"
    records = [
        ("SYN-A", "2011-01-01", None, "SYN-1", "합성업체"),
        ("SYN-A", "2011-02-01", None, "SYN-2", "별도업체"),
        ("SYN-B", day if date_column == "approval_date" else "2014-01-01",
         day if date_column == "first_approval_date" else None, "SYN-3", "제작소"),
        ("SYN-C", day, None, "SYN-31", "합성업체"),
    ]
    with repo._db:
        repo._db.executemany("""
            INSERT INTO approval_catalog(approval_no_norm, approval_no, approval_date, first_approval_date,
                                         model_code, device_name, importer, inferred_category, source_version)
            VALUES (?1, ?1, ?2, ?3, ?4, '합성기기', ?5, 'generic', 'synthetic')
        """, records)
    match = repo.match_approval_catalog
    candidates = match("제SYN-A호", "2012년 06월 30일", "syn 3", "합성업체")
    assert [(c.approval_no, c.model_code) for c in candidates] == [
        ("SYN-A", "SYN-1"), ("SYN-A", "SYN-2"), ("SYN-B", "SYN-3")]
    assert [c.model_code for c in match("SYN-A", day, "SYN-4", "합성업체")] == ["SYN-1"]
    assert [c.model_code for c in match("SYN-A", day, "SYN-2", "합성업체")] == ["SYN-2"]


def test_korean_dates_normalize_and_validate_the_calendar(repo):
    device = DeviceRecord(SERIAL, "SYN-M", "", "", "", "2012년 06월 30일", "2024년2월29일")
    saved = repo.register_device(device, ["2012년 06월 31일", "2020년 2월 29일", "2023년 2월 29일"])
    assert saved == replace(device, approval_date="2012-06-30", acquisition_date="2024-02-29",
                            first_exam_date="2020-02-29", last_exam_date="2020-02-29")
    with pytest.raises(DatabaseError) as error:
        finalize(repo, exam_date="2023년 2월 29일")
    assert error.value.code == "INVALID_RECORD"
    saved = repo.register_device(replace(device, approval_date="43831.5", acquisition_date="2012.06"), [])
    assert (saved.approval_date, saved.acquisition_date) == ("2020-01-01", "2012-06")
