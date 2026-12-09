import hashlib
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from threading import RLock
from typing import Callable, Sequence, get_args

from b3_cropper.contracts import (
    DEFAULT_GENERIC_SPEC,
    ApprovalCatalogEntry,
    B3Error,
    ChunkReviewItem,
    DeviceCategory,
    DeviceRecord,
    ExamTarget,
    GateVerdictCode,
    HumanCorrectionRecord,
    LcdExamSummaryRow,
    ModelSpec,
    ScreenRule,
    TemplateFieldSpec,
    TemplateSpec,
    ValueEdit,
)


class DatabaseError(B3Error):
    """SQLite repository and approval catalog parsing error."""


DeviceDBError = DatabaseError


def _db_operation(operation):
    def translated(self, *args, **kwargs):
        try:
            # Hold the connection through cursor consumption and transaction exit.
            # Repository operations may call other decorated operations.
            with self._db_lock:
                return operation(self, *args, **kwargs)
        except sqlite3.Error as exc:
            raise DeviceDBError("DB_ERROR", str(exc)) from exc

    translated.__wrapped__ = operation
    translated.__name__ = operation.__name__
    translated.__doc__ = operation.__doc__
    return translated


def _valid_utf8_str(val, code="INVALID_TEXT"):
    if not isinstance(val, str):
        raise DeviceDBError(code, "Expected UTF-8 text")
    try:
        val.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DeviceDBError(code, "Expected UTF-8 text") from exc
    return val


def _read_snapshot(operation):
    """Keep related reads on one SQLite snapshot, including while another connection merges equipment."""
    @_db_operation
    def read(self, *args, **kwargs):
        if self._db.in_transaction:
            return operation(self, *args, **kwargs)
        with self._db:
            self._db.execute("BEGIN")
            return operation(self, *args, **kwargs)
    return read


def _valid_sqlite_int(val, *, lo=1, hi=(1 << 62)):
    return type(val) is int and lo <= val <= hi


_GATE_VERDICTS = get_args(GateVerdictCode)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog_meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_catalog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    approval_no_norm TEXT NOT NULL, approval_no TEXT NOT NULL,
    approval_date TEXT NOT NULL, first_approval_date TEXT,
    model_code TEXT NOT NULL, device_name TEXT NOT NULL, importer TEXT NOT NULL,
    manufacturer TEXT NOT NULL DEFAULT '',
    inferred_category TEXT NOT NULL CHECK (inferred_category IN ('sampling','dust','generic')),
    source_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_catalog_appno ON approval_catalog(approval_no_norm);
CREATE INDEX IF NOT EXISTS idx_catalog_date ON approval_catalog(approval_date);
CREATE TABLE IF NOT EXISTS model_specs (
    model_code TEXT PRIMARY KEY,
    category TEXT NOT NULL CHECK (category IN ('sampling','dust','generic')),
    screen_rules_json TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS devices (
    id INTEGER PRIMARY KEY AUTOINCREMENT, serial_no TEXT NOT NULL UNIQUE,
    model_code TEXT NOT NULL, device_name TEXT NOT NULL, maker TEXT NOT NULL,
    approval_no TEXT NOT NULL, approval_date TEXT NOT NULL, acquisition_date TEXT NOT NULL,
    first_exam_date TEXT, last_exam_date TEXT, extra_fields_json TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, is_registered INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_devices_serial ON devices(serial_no);
CREATE INDEX IF NOT EXISTS idx_devices_model ON devices(model_code);
CREATE TABLE IF NOT EXISTS exam_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, device_id INTEGER NOT NULL REFERENCES devices(id),
    exam_date TEXT NOT NULL, photo_first TEXT NOT NULL, values_json TEXT NOT NULL,
    sha256_json TEXT NOT NULL, created_at TEXT NOT NULL,
    edits_json TEXT NOT NULL DEFAULT '[]', session_uuid TEXT,
    export_state TEXT NOT NULL DEFAULT 'exported', export_snapshot_json TEXT
);
CREATE TABLE IF NOT EXISTS photo_export_batches (
    retry_key TEXT PRIMARY KEY, request_sha256 TEXT NOT NULL, records_json TEXT NOT NULL
);
"""

def _chunk_table_sql(verdicts):
    # Only the contract and historical constants are supplied here.
    allowed = ", ".join(f"'{code}'" for code in verdicts)
    return f"""CREATE TABLE IF NOT EXISTS exam_chunk_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        exam_log_id INTEGER NOT NULL, device_id INTEGER NOT NULL, photo_index INTEGER NOT NULL,
        template_key TEXT NOT NULL, template_revision INTEGER NOT NULL, field_key TEXT NOT NULL,
        source_sha256 TEXT NOT NULL, lcd_box_ltrb_json TEXT NOT NULL,
        rot_cw INTEGER NOT NULL CHECK (rot_cw IN (0,90,180,270)),
        gate_verdict TEXT NOT NULL CHECK (gate_verdict IN ({allowed})),
        ai_raw_value TEXT, final_value TEXT,
        review_action TEXT NOT NULL CHECK (review_action IN ('auto_confirmed','force_approved','edited','excluded')),
        exclude_reason TEXT NOT NULL DEFAULT '', chunk_png BLOB NOT NULL,
        review_source TEXT CHECK (review_source IN ('human_approved','human_edited','ai_auto','human_excluded')),
        UNIQUE(exam_log_id, photo_index, field_key),
        FOREIGN KEY(exam_log_id, device_id) REFERENCES exam_logs(id, device_id)
    )"""


_LCD_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS field_collection_setting (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), enabled INTEGER NOT NULL CHECK(enabled IN (0,1)))""",
    """CREATE TABLE IF NOT EXISTS field_ocr_images (sha256 TEXT PRIMARY KEY NOT NULL, png BLOB NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS field_ocr_samples (
        id INTEGER PRIMARY KEY, visit_id TEXT NOT NULL, version INTEGER NOT NULL, photo TEXT NOT NULL,
        screen TEXT NOT NULL, field TEXT NOT NULL, metadata TEXT NOT NULL,
        panel_sha TEXT NOT NULL REFERENCES field_ocr_images(sha256),
        field_sha TEXT NOT NULL REFERENCES field_ocr_images(sha256),
        FOREIGN KEY(visit_id,version) REFERENCES field_inspection_versions(visit_id,version),
        UNIQUE(visit_id,version,photo,screen,field))""",
    """CREATE TABLE IF NOT EXISTS field_registered_dates (
        legacy_id INTEGER NOT NULL REFERENCES devices(id), day TEXT NOT NULL, PRIMARY KEY(legacy_id,day))""",
    """INSERT OR IGNORE INTO field_registered_dates
       SELECT f.id,f.day FROM (SELECT id,first_exam_date AS day FROM devices UNION SELECT id,last_exam_date FROM devices) f
       WHERE f.day IS NOT NULL AND NOT EXISTS(SELECT 1 FROM exam_logs e WHERE e.device_id=f.id AND e.exam_date=f.day)
       AND NOT EXISTS(SELECT 1 FROM catalog_meta WHERE key='field_registered_dates_seeded')""",
    "INSERT OR IGNORE INTO catalog_meta(key,value) VALUES('field_registered_dates_seeded','1')",
    """CREATE VIEW IF NOT EXISTS field_all_date_sources AS
       SELECT * FROM field_date_sources WHERE source!='legacy_device'
       UNION ALL SELECT f.id,r.day,'legacy_device',r.legacy_id,NULL FROM field_registered_dates r
       JOIN field_equipment f ON f.legacy_id=r.legacy_id""",
    """CREATE TABLE IF NOT EXISTS field_inspections (
        visit_id TEXT PRIMARY KEY NOT NULL, equipment_id INTEGER NOT NULL REFERENCES field_equipment(id))""",
    """CREATE TABLE IF NOT EXISTS field_inspection_versions (
        visit_id TEXT NOT NULL REFERENCES field_inspections(visit_id), version INTEGER NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('draft','confirmed')), exam_date TEXT,
        snapshot TEXT NOT NULL, request_key TEXT NOT NULL, request_hash TEXT NOT NULL,
        PRIMARY KEY(visit_id,version), UNIQUE(visit_id,request_key))""",
    """CREATE VIEW IF NOT EXISTS field_latest_versions AS SELECT v.* FROM field_inspection_versions v
       WHERE NOT EXISTS (SELECT 1 FROM field_inspection_versions newer
                         WHERE newer.visit_id=v.visit_id AND newer.version>v.version)""",
    """CREATE TABLE IF NOT EXISTS field_exam_links (
        visit_id TEXT PRIMARY KEY REFERENCES field_inspections(visit_id),
        exam_log_id INTEGER NOT NULL UNIQUE REFERENCES exam_logs(id))""",
    """CREATE VIEW IF NOT EXISTS field_date_sources AS
        SELECT i.equipment_id,v.exam_date AS day,'inspection' AS source,i.visit_id AS ref,v.version
        FROM field_latest_versions v JOIN field_inspections i USING(visit_id) WHERE v.state='confirmed'
        UNION ALL SELECT p.equipment_id,j.value,'record',p.id,NULL
        FROM field_record_pages p,json_each(p.dates_json) j
        UNION ALL SELECT f.id,l.exam_date,'legacy_exam',l.id,NULL FROM field_equipment f
        JOIN exam_logs l ON l.device_id=f.legacy_id WHERE NOT EXISTS
        (SELECT 1 FROM field_exam_links k JOIN field_latest_versions v USING(visit_id)
         WHERE k.exam_log_id=l.id AND v.state='confirmed')
        UNION ALL SELECT f.id,old.day,'legacy_device',old.id,NULL FROM field_equipment f
        JOIN (SELECT id,first_exam_date AS day FROM devices UNION SELECT id,last_exam_date FROM devices) old
        ON old.id=f.legacy_id WHERE old.day IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM exam_logs l WHERE l.device_id=old.id AND l.exam_date=old.day)""",
    """CREATE TABLE IF NOT EXISTS field_record_pages (
        id INTEGER PRIMARY KEY, file_sha TEXT NOT NULL, page_index INTEGER NOT NULL,
        equipment_id INTEGER NOT NULL REFERENCES field_equipment(id),
        serial TEXT NOT NULL, fields_json TEXT NOT NULL, dates_json TEXT NOT NULL,
        UNIQUE(file_sha,page_index))""",
    """CREATE TABLE IF NOT EXISTS field_equipment (
        id INTEGER PRIMARY KEY, sticker TEXT UNIQUE,
        legacy_id INTEGER UNIQUE REFERENCES devices(id), model TEXT NOT NULL DEFAULT '',
        name TEXT NOT NULL DEFAULT '')""",
    """CREATE TRIGGER IF NOT EXISTS field_equipment_on_device AFTER INSERT ON devices
       BEGIN INSERT OR IGNORE INTO field_equipment(legacy_id) VALUES(NEW.id); END""",
    "INSERT OR IGNORE INTO field_equipment(legacy_id) SELECT id FROM devices",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_exam_logs_session_uuid ON exam_logs(session_uuid)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_exam_logs_id_device ON exam_logs(id, device_id)",
    """CREATE TABLE IF NOT EXISTS serial_templates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        device_id INTEGER NOT NULL REFERENCES devices(id),
        template_key TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
        panel_mode TEXT NOT NULL CHECK (panel_mode IN ('mono_lcd','tft_inner_white')),
        canon_w INTEGER NOT NULL, canon_h INTEGER NOT NULL, fields_json TEXT NOT NULL,
        ref_flat_png BLOB, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        UNIQUE(device_id, template_key)
    )""",
    """CREATE TABLE IF NOT EXISTS lcd_drafts (
        session_uuid TEXT PRIMARY KEY NOT NULL, serial_no TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version > 0), payload TEXT NOT NULL,
        review_mode TEXT NOT NULL, updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_lcd_drafts_serial_time ON lcd_drafts(serial_no, updated_at)",
    """CREATE TABLE IF NOT EXISTS lcd_discarded_versions (
        session_uuid TEXT PRIMARY KEY NOT NULL, version INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS lcd_draft_blobs (
        session_uuid TEXT NOT NULL REFERENCES lcd_drafts(session_uuid) ON DELETE CASCADE,
        sha256 TEXT NOT NULL, content BLOB NOT NULL, PRIMARY KEY(session_uuid, sha256)
    )""",
    _chunk_table_sql(_GATE_VERDICTS),
    """CREATE TABLE IF NOT EXISTS lcd_review_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        exam_log_id INTEGER NOT NULL REFERENCES exam_logs(id),
        evidence_json TEXT NOT NULL, chunk_png BLOB NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_lcd_review_history_log ON lcd_review_history(exam_log_id)",
    """CREATE TABLE IF NOT EXISTS human_corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chunk_reading_id INTEGER NOT NULL UNIQUE REFERENCES exam_chunk_readings(id),
        wrong_value TEXT NOT NULL, fixed_value TEXT NOT NULL, gate_verdict TEXT NOT NULL, created_at TEXT NOT NULL
    )""",
)

_FLOW = ScreenRule("alicat", "LPM", "number")
_SEEDS = (
    ModelSpec("SAMPLING_STD", "sampling", (ScreenRule("defender", "Avg"), _FLOW)),
    ModelSpec("BAM 1020", "dust", (
        ScreenRule("bam_setup", "ABS", "x1000"),
        ScreenRule("bam_cal", "CAL MASS", "x1000"),
        ScreenRule("bam_conc", "Conc", "x1000"), _FLOW,
    )),
    ModelSpec("MEZUS 610", "dust", (ScreenRule("mezus_density", "필름밀도", "x1000"), _FLOW)),
)

_ALIASES = {
    "approval_no": ("형식승인번호", "승인번호", "인증서번호"),
    "approval_date": ("승인일자", "형식승인연월일", "승인연월일", "인증일자", "인증(변경)일자", "변경승인일자"),
    "model_code": ("모델명", "형식", "기기형식"),
    "device_name": ("기기명", "기기명칭", "품명", "제품명"),
    "importer": ("업체명", "수입사", "신청기관", "상호"),
    "manufacturer": ("제작사", "제조사"),
    "note": ("비고", "비고(최초인증일자)"),
}
_HEADERS = {label: field for field, labels in _ALIASES.items() for label in labels}
_REQUIRED = {"approval_no", "approval_date", "model_code", "device_name", "importer"}
_DATE = re.compile(
    r"(?<!\d)(\d{4})\s*(?:[./-]\s*(\d{1,2})\s*[./-]\s*(\d{1,2})\.?"
    r"|년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일)(?!\d)"
)
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—−", "-"))
_ROMAN = str.maketrans(dict(zip("ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ∑", (
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "",
))))


def _date_from_match(match):
    if match:
        try:
            return date(*(int(part) for part in match.groups() if part is not None)).isoformat()
        except ValueError:
            pass
    return ""


def _date_text(value, *, strict=False):
    value = value.strip()
    if strict and not value.isdigit():
        return _date_from_match(_DATE.fullmatch(value))
    serial = re.fullmatch(r"([0-9]{5})(?:\.[0-9]+)?", value)
    if serial and 30000 <= int(serial[1]) <= 70000:
        return (date(1899, 12, 30) + timedelta(days=int(serial[1]))).isoformat()
    month = re.fullmatch(r"([0-9]{4})[.-]([0-9]{1,2})", value)
    if month and int(month[1]) > 0 and 1 <= int(month[2]) <= 12:
        return f"{month[1]}-{int(month[2]):02d}"
    return _date_from_match(_DATE.search(value))


def _approval_key(value):
    return "".join(value.split()).translate(_DASHES).removeprefix("제").removesuffix("호").upper()


def _model_key(value):
    return "".join(value.upper().split()).translate(_DASHES).replace("-", "").translate(_ROMAN)


def _category(approval, name) -> DeviceCategory:
    if any(code in approval for code in ("IASM", "APSC", "ASSD", "ASSG")) or "시료채취" in name:
        return "sampling"
    if any(code in approval for code in ("IAMS", "AACMS", "APMC")) or "먼지" in name:
        return "dust"
    return "generic"


def _xml(archive, name):
    # ZIP codecs can raise different decompression errors for corrupt members.
    try:
        return ET.fromstring(archive.read(name))
    except Exception as exc:
        raise DatabaseError("INVALID_CATALOG_FILE", f"공고 내부 파일을 읽을 수 없음: {name}") from exc


def _string_item(element):
    if element is None:
        return ""
    return "".join(t.text or "" for t in element.findall("{*}t") + element.findall("{*}r/{*}t"))


def _xlsx_rows(sheet, strings):
    for row in sheet.findall(".//{*}sheetData/{*}row"):
        cells = {}
        column = 0
        for cell in row.findall("{*}c"):
            reference = cell.get("r")
            if reference:
                address = re.fullmatch(r"([A-Z]+)[1-9]\d*", reference.upper())
                if not address:
                    raise ValueError("잘못된 셀 주소")
                column = 0
                for letter in address[1]:
                    column = column * 26 + ord(letter) - ord("A") + 1
                column -= 1
            value = cell.findtext("{*}v", "")
            if cell.get("t") == "s":
                index = int(value)
                if not 0 <= index < len(strings):
                    raise ValueError("잘못된 공유 문자열 번호")
                value = strings[index]
            elif cell.get("t") == "inlineStr":
                value = _string_item(cell.find("{*}is"))
            cells[column] = value.strip()
            column += 1
        yield cells


def _hwpx_rows(table):
    for row in table.findall("{*}tr"):
        yield {
            i: "".join("".join(t.itertext()) for t in cell.iterfind(".//{*}t")).strip()
            for i, cell in enumerate(row.findall("{*}tc"))
        }


def _tables(archive, suffix):
    members = sorted(archive.namelist())
    if suffix == ".xlsx":
        strings = []
        if "xl/sharedStrings.xml" in members:
            strings = [_string_item(si) for si in _xml(archive, "xl/sharedStrings.xml").findall("{*}si")]
        for name in members:
            if re.fullmatch(r"xl/worksheets/sheet[^/]*\.xml", name):
                yield _xlsx_rows(_xml(archive, name), strings)
    else:
        for name in members:
            if re.fullmatch(r"Contents/section[^/]*\.xml", name):
                section = _xml(archive, name)
                for element in section.iter():
                    if element.tag.rsplit("}", 1)[-1] == "tbl":
                        yield _hwpx_rows(element)


def _catalog_entries(path):
    found_header = False
    try:
        with zipfile.ZipFile(path) as archive:
            for rows in _tables(archive, path.suffix.lower()):
                columns = {}
                for cells in rows:
                    headers = {_HEADERS[label]: col for col, text in cells.items()
                               if (label := "".join(text.split())) in _HEADERS}
                    if _REQUIRED <= headers.keys():
                        columns = headers
                        found_header = True
                        continue
                    if not columns:
                        continue
                    fields = {field: cells.get(col, "") for field, col in columns.items()}
                    if not fields["model_code"]:
                        continue
                    approval = _approval_key(fields["approval_no"])
                    yield ApprovalCatalogEntry(
                        approval_no=fields["approval_no"], approval_date=_date_text(fields["approval_date"]),
                        first_approval_date=_date_from_match(_DATE.search(fields.get("note", ""))) or None,
                        model_code=fields["model_code"], device_name=fields["device_name"],
                        importer=fields["importer"], manufacturer=fields.get("manufacturer", ""),
                        inferred_category=_category(approval, fields["device_name"]),
                    )
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        raise DatabaseError("INVALID_CATALOG_FILE", f"공고 파일을 읽을 수 없음: {path.name}") from exc
    if not found_header:
        raise DatabaseError("INVALID_CATALOG_FILE", "필수 열이 있는 공고 헤더를 찾을 수 없음")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _entry(row):
    return ApprovalCatalogEntry(**{field: row[field] for field in ApprovalCatalogEntry.__dataclass_fields__})


def _similarity(left, right):
    return SequenceMatcher(None, left, right).ratio() if left and right else 0.0


def _company_key(value):
    return "".join(value.casefold().split()).replace("(주)", "").replace("주식회사", "")


def _company_score(key, row):
    score = 0.0
    for field in ("importer", "manufacturer"):
        name = _company_key(row[field])
        if key and name:
            if key == name:
                return 1.0
            ratio = _similarity(key, name)
            if key in name or name in key:
                score = max(score, 0.9 + 0.1 * ratio)
            elif ratio >= 0.65:
                score = max(score, ratio)
    return score


def _prefer_company(rows, maker):
    if len(rows) < 2 or not maker.strip():
        return rows
    key = _company_key(maker)
    scores = [_company_score(key, row) for row in rows]
    highest = max(scores)
    return [row for row, score in zip(rows, scores) if score == highest]


_DEVICE_METADATA = ("model_code","device_name","maker","approval_no","approval_date","acquisition_date","extra_fields")


def _metadata_digest(record):
    raw = json.dumps([getattr(record, k) for k in _DEVICE_METADATA], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _editable_record(record):
    return replace(record, edit_origin=(_metadata_digest(record), record.first_exam_date, record.last_exam_date))


def _historical_record(raw, fallback=None):
    # Old snapshots have no edit provenance. Replays are for output, never for registration.
    record = DeviceRecord(**raw) if raw is not None else _record(fallback)
    return replace(record, edit_revision=0, edit_origin=None)


def _record(row):
    fields = {field: row[field] for field in DeviceRecord.__dataclass_fields__ if field in row.keys()}
    extra = row["extra_fields_json"]
    return _editable_record(DeviceRecord(**fields, extra_fields=json.loads(extra) if extra is not None else None))


def _spec(row):
    rules = json.loads(row["screen_rules_json"])
    for rule in rules:
        if rule.get("valid_range") is not None:
            rule["valid_range"] = tuple(rule["valid_range"])
    # ScreenRule supplies the default expected_unit for legacy JSON rows.
    return ModelSpec(row["model_code"], row["category"], tuple(ScreenRule(**rule) for rule in rules))


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _string_map(value):
    return isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())


def _export_previous_date(snapshot, override):
    stored = snapshot.get("export_last_exam_date_override")
    if stored is not None:
        return stored
    if "review_mode" in snapshot or override is None:
        return snapshot.get("prev_last_exam_date")
    return override


def _named_export_values(chunks, values):
    exported = [c for c in chunks if c.export_csv and c.review_action != "excluded"]
    if len(exported) != len(values):
        return None  # A positional repository caller need not supply one chunk per export column.
    keys = [c.field_key for c in exported]
    if len(set(keys)) < len(keys):
        keys = [f"{c.photo_index}:{c.field_key}" for c in exported]
    return dict(zip(keys, values))


def _finite_box(box):
    return (isinstance(box, (tuple, list)) and len(box) == 4
            and all(type(v) in (int, float) and -float("inf") < v < float("inf") for v in box))


def _validate_template(serial_no, template):
    if not (isinstance(template, TemplateSpec) and _nonblank(serial_no) and _nonblank(template.template_key)
            and template.panel_mode in ("mono_lcd", "tft_inner_white")
            and _valid_sqlite_int(template.canon_w, lo=2, hi=4096)
            and _valid_sqlite_int(template.canon_h, lo=2, hi=4096)
            and _valid_sqlite_int(template.revision) and isinstance(template.fields, (tuple, list)) and template.fields
            and (template.ref_flat_png is None or isinstance(template.ref_flat_png, bytes))):
        raise DatabaseError("INVALID_TEMPLATE", "잘못된 LCD 템플릿")
    _valid_utf8_str(serial_no, "INVALID_TEMPLATE")
    _valid_utf8_str(template.template_key, "INVALID_TEMPLATE")
    if template.template_key.strip().casefold() == "unknown":
        raise DatabaseError("INVALID_TEMPLATE", "예약된 양식 키(unknown)는 사용할 수 없음")
    keys = set()
    for field in template.fields:
        if not (isinstance(field, TemplateFieldSpec) and _nonblank(field.field_key)
                and field.field_key not in keys and _nonblank(field.label) and _finite_box(field.rel_box)
                and field.convert in ("number", "x1000") and isinstance(field.format_regex, str)
                and type(field.export_csv) is bool and type(field.export_order) is int
                and type(field.caution_count) is int and field.caution_count >= 0):
            raise DatabaseError("INVALID_TEMPLATE", "잘못된 LCD 필드")
        for value in (field.field_key, field.label, field.format_regex):
            _valid_utf8_str(value, "INVALID_TEMPLATE")
        left, top, right, bottom = field.rel_box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise DatabaseError("INVALID_TEMPLATE", "잘못된 LCD 필드 좌표")
        try:
            re.compile(field.format_regex)
        except (re.error, OverflowError, RecursionError) as exc:
            raise DatabaseError("INVALID_TEMPLATE", "잘못된 LCD 필드 정규식") from exc
        keys.add(field.field_key)


def _template_fields(fields_json):
    fields = []
    for field in json.loads(fields_json):
        field["rel_box"] = tuple(field["rel_box"])
        fields.append(TemplateFieldSpec(**field))
    return tuple(fields)


def _template(row):
    return TemplateSpec(row["template_key"], row["panel_mode"], row["canon_w"], row["canon_h"],
                        _template_fields(row["fields_json"]), row["revision"], row["ref_flat_png"])


def _field_geometry(fields):
    return [(f["field_key"], tuple(f["rel_box"])) for f in fields]


def _validate_chunk(chunk):
    if not isinstance(chunk, ChunkReviewItem):
        raise DatabaseError("INVALID_RECORD", "잘못된 LCD 판독 항목")
    if chunk.review_action not in ("auto_confirmed", "force_approved", "edited", "excluded"):
        raise DatabaseError("UNRESOLVED_CHUNKS", "확정되지 않은 LCD 판독 항목")
    if chunk.review_action == "excluded" and not _nonblank(chunk.exclude_reason):
        raise DatabaseError("MISSING_EXCLUDE_REASON", "제외 사유가 필요함")
    if not (isinstance(chunk.chunk_png_bytes, bytes) and chunk.chunk_png_bytes
            and isinstance(chunk.source_sha256, str) and re.fullmatch(r"[0-9A-Fa-f]{64}", chunk.source_sha256)
            and _finite_box(chunk.lcd_box_ltrb) and type(chunk.rot_cw) is int and chunk.rot_cw in (0, 90, 180, 270)):
        raise DatabaseError("INVALID_RECORD", "잘못된 LCD 이미지, 해시 또는 좌표")
    if (not _valid_sqlite_int(chunk.photo_index, lo=0) or not _valid_sqlite_int(chunk.template_revision)
            or chunk.gate_verdict not in _GATE_VERDICTS):
        raise DatabaseError("INVALID_CHUNK_READING", "Invalid LCD chunk index, revision or gate verdict")
    for value in (chunk.field_key, chunk.template_key, chunk.ai_raw_value, chunk.final_value, chunk.exclude_reason):
        _valid_utf8_str(value, "INVALID_CHUNK_READING")


_REVIEW_SOURCE = {
    'force_approved': 'human_approved',
    'edited': 'human_edited',
    'auto_confirmed': 'ai_auto',
    'excluded': 'human_excluded',
}


def _draft_key(serial_no, session_uuid):
    serial = _valid_utf8_str(serial_no, 'INVALID_RECORD').strip()
    session = _valid_utf8_str(session_uuid, 'INVALID_RECORD').strip()
    if not serial or not session:
        raise DatabaseError('INVALID_RECORD', 'LCD draft requires a serial number and session UUID')
    return serial, session


def _check_draft_version(row, serial, expected_version):
    version = row['version'] if row is not None else 0
    if ((row is not None and row['serial_no'] != serial) or
            (expected_version is not None and
             (not _valid_sqlite_int(expected_version, lo=0) or expected_version != version))):
        raise DatabaseError('DRAFT_CONFLICT', 'LCD draft owner or version changed')
    return version


def _snapshot_exclusions(excluded_photos):
    if excluded_photos is None:
        return {}
    if not isinstance(excluded_photos, dict):
        raise DatabaseError('INVALID_RECORD', 'Expected photo exclusions keyed by photo index')
    result = {}
    for index, reason in excluded_photos.items():
        if not _valid_sqlite_int(index, lo=0) or not _nonblank(reason):
            raise DatabaseError('INVALID_RECORD', 'Invalid photo exclusion index or reason')
        result[str(index)] = _valid_utf8_str(reason, 'INVALID_RECORD')
    return result


def _template_definition(template):
    # Review corrections update caution counts without changing the definition.
    fields = tuple(replace(f, rel_box=tuple(f.rel_box), caution_count=0) for f in template.fields)
    return replace(template, fields=fields)


def _check_template_base(row, expected, expect_new):
    if ((expect_new and row is not None) or
            (expected is not None and (row is None or
             _template_definition(_template(row)) != _template_definition(expected)))):
        raise DatabaseError("STALE_TEMPLATE", "다른 창에서 변경한 템플릿을 다시 불러와 주세요.")


def _valid_rule(rule):
    if not isinstance(rule, ScreenRule) or not (_nonblank(rule.screen_type) and _nonblank(rule.target_label)):
        return False
    if rule.convert not in ("number", "x1000") or not isinstance(rule.expected_unit, str):
        return False
    bounds = rule.valid_range
    return bounds is None or (
        isinstance(bounds, (tuple, list)) and len(bounds) == 2
        and all(type(x) in (int, float) and -float("inf") < x < float("inf") for x in bounds)
        and bounds[0] <= bounds[1]
    )


class SQLiteDeviceRepository:
    def __init__(self, db_path: str | Path):
        self._db_lock = RLock()
        self._open(db_path)

    @_db_operation
    def _open(self, db_path: str | Path):
        self._db = sqlite3.connect(db_path, isolation_level="IMMEDIATE", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                device_columns = {row["name"] for row in self._db.execute("PRAGMA table_info(devices)")}
                if "is_registered" not in device_columns:
                    self._db.execute("ALTER TABLE devices ADD COLUMN is_registered INTEGER NOT NULL DEFAULT 1")
                columns = {row["name"] for row in self._db.execute("PRAGMA table_info(exam_logs)")}
                if "edits_json" not in columns:
                    self._db.execute("ALTER TABLE exam_logs ADD COLUMN edits_json TEXT NOT NULL DEFAULT '[]'")
                if "session_uuid" not in columns:
                    self._db.execute("ALTER TABLE exam_logs ADD COLUMN session_uuid TEXT")
                if "export_state" not in columns:
                    self._db.execute("ALTER TABLE exam_logs ADD COLUMN export_state TEXT NOT NULL DEFAULT 'exported'")
                if "export_snapshot_json" not in columns:
                    self._db.execute("ALTER TABLE exam_logs ADD COLUMN export_snapshot_json TEXT")
                # SQLite cannot alter a CHECK in place. Rebuild both sides of the
                # corrections FK in this transaction, retaining IDs and historical verdicts.
                chunks = self._db.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='exam_chunk_readings'"
                ).fetchone()
                migrate_verdicts = chunks is not None and any(
                    f"'{code}'" not in chunks["sql"] for code in _GATE_VERDICTS
                )
                if migrate_verdicts:
                    self._db.execute("ALTER TABLE human_corrections RENAME TO old_human_corrections")
                    self._db.execute("ALTER TABLE exam_chunk_readings RENAME TO old_exam_chunk_readings")
                    # Historical rows keep their original audit codes.
                    historical = ("fail_ghost_or_blur", "fail_glare_or_clip", "fail_blank_or_noise")
                    retained = [code for code in historical if f"'{code}'" in chunks["sql"]]
                    self._db.execute(_chunk_table_sql((*_GATE_VERDICTS, *retained)))
                for statement in _LCD_SCHEMA:
                    self._db.execute(statement)
                if "chunk_ref" not in {r["name"] for r in self._db.execute("PRAGMA table_info(field_ocr_images)")}:
                    self._db.execute("ALTER TABLE field_ocr_images ADD COLUMN chunk_ref INTEGER REFERENCES exam_chunk_readings(id)")
                if "merged_into" not in {r["name"] for r in self._db.execute("PRAGMA table_info(field_equipment)")}:
                    self._db.execute("ALTER TABLE field_equipment ADD COLUMN merged_into INTEGER REFERENCES field_equipment(id)")
                if "identity_revision" not in {r["name"] for r in self._db.execute("PRAGMA table_info(field_equipment)")}:
                    self._db.execute("ALTER TABLE field_equipment ADD COLUMN identity_revision INTEGER NOT NULL DEFAULT 1")
                if "record_serial" not in {r["name"] for r in self._db.execute("PRAGMA table_info(field_equipment)")}:
                    self._db.execute("ALTER TABLE field_equipment ADD COLUMN record_serial TEXT")
                    self._db.execute("""UPDATE field_equipment SET record_serial=(
                        SELECT CASE WHEN count(DISTINCT p.serial)=1 THEN min(p.serial) END
                        FROM field_record_pages p WHERE p.equipment_id=field_equipment.id) WHERE legacy_id IS NULL""")
                self._db.execute("""CREATE VIEW IF NOT EXISTS field_editable_devices AS
                    SELECT d.*, f.id AS edit_equipment_id, f.identity_revision AS edit_revision
                    FROM devices d JOIN field_equipment f ON f.legacy_id=d.id""")
                self._db.execute("""CREATE TRIGGER IF NOT EXISTS field_identity_on_serial_change
                    AFTER UPDATE OF serial_no ON devices WHEN OLD.serial_no <> NEW.serial_no
                    BEGIN UPDATE field_equipment SET identity_revision=identity_revision+1 WHERE legacy_id=NEW.id; END""")
                chunk_columns = [row['name'] for row in self._db.execute('PRAGMA table_info(exam_chunk_readings)')]
                if 'review_source' not in chunk_columns:
                    self._db.execute("""ALTER TABLE exam_chunk_readings ADD COLUMN review_source TEXT
                        CHECK (review_source IN ('human_approved','human_edited','ai_auto','human_excluded'))""")
                if migrate_verdicts:
                    old_columns = {row['name'] for row in self._db.execute('PRAGMA table_info(old_exam_chunk_readings)')}
                    # The destination was just created from our schema. An older
                    # source has no provenance column, so its rows retain NULL.
                    common = ', '.join(name for name in chunk_columns if name in old_columns)
                    self._db.execute(f"INSERT INTO exam_chunk_readings ({common}) SELECT {common} FROM old_exam_chunk_readings")
                    self._db.execute("INSERT INTO human_corrections SELECT * FROM old_human_corrections")
                    self._db.execute("""
                        UPDATE sqlite_sequence AS current SET seq=max(seq, coalesce(
                            (SELECT old.seq FROM sqlite_sequence AS old WHERE old.name='old_' || current.name), 0))
                        WHERE current.name IN ('exam_chunk_readings', 'human_corrections')
                    """)
                    self._db.execute("DROP TABLE old_human_corrections")
                    self._db.execute("DROP TABLE old_exam_chunk_readings")
                self._db.executemany(
                    "INSERT OR IGNORE INTO model_specs(model_code, category, screen_rules_json, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    [(s.model_code, s.category, _json([asdict(r) for r in s.screen_rules]), _now()) for s in _SEEDS],
                )
        except Exception:
            self.close()
            raise

    @_db_operation
    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    @_db_operation
    def lcd_exam_device_id(self, exam_log_id: int) -> int:
        row = self._db.execute("SELECT device_id FROM exam_logs WHERE id=?", (exam_log_id,)).fetchone()
        if not row:
            raise DatabaseError("EXAM_NOT_FOUND", "Unknown B3 inspection")
        return row[0]

    @_db_operation
    def set_ocr_collection(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise DatabaseError("INVALID_SETTING", "Expected a Boolean")
        with self._db:
            self._db.execute("INSERT OR REPLACE INTO field_collection_setting VALUES(1,?)", (enabled,))

    @_db_operation
    def ocr_collection_enabled(self) -> bool:
        row = self._db.execute("SELECT enabled FROM field_collection_setting WHERE singleton=1").fetchone()
        return bool(row and row[0])

    @_db_operation
    def review_capture_request(self, visit_id, request_key):
        row = self._db.execute("SELECT snapshot FROM field_inspection_versions WHERE visit_id=? AND request_key=?",
                               (visit_id,request_key)).fetchone()
        if row:
            results = json.loads(row[0])["results"]
            return "review_fields" in results, results.get("review_fields", [])
        return self.ocr_collection_enabled(), None

    @_db_operation
    def _store_review_sample(self, visit_id, version, descriptor, panel_png, field_png):
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if not self.ocr_collection_enabled():
                return None
            visit = self.inspection_version(visit_id, version)
            return self._store_confirmed_field(visit, descriptor, panel_png, field_png)

    def _store_confirmed_field(self, visit, descriptor, panel_png, field_png):
        snapshot = visit["snapshot"]
        if (visit["state"] != "confirmed" or descriptor not in snapshot["results"].get("review_fields", [])
                or descriptor["photo"] not in snapshot["photos"]):
            raise DatabaseError("SAMPLE_CONFLICT", "Sample does not match the confirmed revision")
        meta = descriptor["metadata"]
        if not descriptor["position_reliable"] or meta["review_source"] not in ("human_approved", "human_edited"):
            return None
        panel_sha, field_sha = (hashlib.sha256(image).hexdigest() for image in (panel_png, field_png))
        if (panel_sha, field_sha) != (descriptor["panel_sha"], descriptor["field_sha"]):
            raise DatabaseError("SAMPLE_CONFLICT", "Image differs from the confirmed evidence")
        key = (visit["visit_id"], visit["version"], descriptor["photo"], descriptor["screen"], descriptor["field"])
        chunk_ref = descriptor.get("b3_chunk_id")
        if chunk_ref is not None:
            chunk = self._db.execute("""SELECT c.*
                FROM exam_chunk_readings c WHERE c.id=?""", (chunk_ref,)).fetchone()
            if (not chunk or chunk["exam_log_id"] != snapshot["results"].get("b3_exam_log_id")
                    or chunk["device_id"] != self.equipment_detail(visit["equipment_id"])["legacy_id"]
                    or chunk["source_sha256"] != key[2] or chunk["field_key"] != key[4] or chunk["chunk_png"] != field_png
                    or (chunk["ai_raw_value"] or "") != meta["ocr_text"] or chunk["template_key"] != key[3]
                    or chunk["review_source"] not in ("human_approved","human_edited")
                    or chunk["review_action"] not in ("force_approved","edited")
                    or chunk["template_revision"] != meta.get("template_revision") or chunk["rot_cw"] != meta.get("rot_cw")
                    or json.loads(chunk["lcd_box_ltrb_json"]) != meta.get("lcd_box_ltrb")):
                raise DatabaseError("INVALID_SAMPLE_LINK", "B3 field belongs to a different image or inspection")
            previous = self._db.execute("""SELECT 1 FROM field_ocr_samples s
                WHERE s.visit_id=? AND s.version<? AND json_extract(s.metadata,'$.b3_chunk_id')=?
                AND json_extract(s.metadata,'$.capture_binding')='reader_source_v1'""",
                (key[0],key[1],chunk_ref)).fetchone()
            if (not previous and (meta["confirmed_text"] != chunk["final_value"]
                                 or meta["review_source"] != chunk["review_source"])):
                # Confirm the business correction even if the first training label has no verifiable human decision.
                attested = meta.get("human_decision")
                if attested != {"visit_id":key[0],"version":key[1],"confirmed_text":meta["confirmed_text"],
                                "review_source":meta["review_source"],"panel_sha":panel_sha,"field_sha":field_sha}:
                    return None
        encoded = json.dumps(meta, sort_keys=True, ensure_ascii=False, allow_nan=False)
        prior = self._db.execute("""SELECT * FROM field_ocr_samples WHERE visit_id=? AND version=?
            AND photo=? AND screen=? AND field=?""", key).fetchone()
        if prior:
            if (prior["panel_sha"], prior["field_sha"], prior["metadata"]) != (panel_sha, field_sha, encoded):
                raise DatabaseError("SAMPLE_CONFLICT", "Store corrections in a new inspection revision")
            return prior["id"]
        # A B3 reference keeps its original PNG alive under a foreign key without copying it.
        self._db.execute("INSERT OR IGNORE INTO field_ocr_images(sha256,png,chunk_ref) VALUES(?,?,?)",
                         (field_sha, b"" if chunk_ref else field_png, chunk_ref))
        self._db.execute("INSERT OR IGNORE INTO field_ocr_images(sha256,png) VALUES(?,?)", (panel_sha, panel_png))
        return self._db.execute("""INSERT INTO field_ocr_samples
            (visit_id,version,photo,screen,field,metadata,panel_sha,field_sha)
            VALUES(?,?,?,?,?,?,?,?)""", (*key, encoded, panel_sha, field_sha)).lastrowid

    @_db_operation
    def review_samples(self, visit_id: str, version: int) -> list[dict]:
        return [{**dict(r), "metadata": json.loads(r["metadata"])} for r in self._db.execute("""
            SELECT s.*,i.equipment_id FROM field_ocr_samples s JOIN field_inspections i USING(visit_id)
            WHERE visit_id=? AND version=? ORDER BY s.id""", (visit_id, version))]

    @_db_operation
    def review_sample(self, sample_id: int) -> dict:
        row = self._db.execute("""SELECT s.*,i.equipment_id,coalesce(pc.chunk_png,p.png) AS panel_png,
            coalesce(fc.chunk_png,f.png) AS field_png
            FROM field_ocr_samples s JOIN field_inspections i USING(visit_id)
            JOIN field_ocr_images p ON s.panel_sha=p.sha256 JOIN field_ocr_images f ON s.field_sha=f.sha256
            LEFT JOIN exam_chunk_readings pc ON pc.id=p.chunk_ref LEFT JOIN exam_chunk_readings fc ON fc.id=f.chunk_ref
            WHERE s.id=?""", (sample_id,)).fetchone()
        if not row:
            raise DatabaseError("SAMPLE_NOT_FOUND", "Unknown sample")
        sample = {**dict(row), "metadata": json.loads(row["metadata"])}
        visit = self.inspection_version(row["visit_id"], row["version"])
        sample["revision_verified"] = (sample["metadata"].get("capture_binding")=="reader_source_v1"
            and hashlib.sha256(sample["panel_png"]).hexdigest()==sample["panel_sha"]
            and hashlib.sha256(sample["field_png"]).hexdigest()==sample["field_sha"] and any(
            all(desc.get(k) == sample[k] for k in ("photo", "screen", "field", "panel_sha", "field_sha", "metadata"))
            for desc in visit["snapshot"]["results"].get("review_fields", [])))
        return sample

    @_db_operation
    def inspection_version(self, visit_id: str, version: int | None = None) -> dict:
        row = self._db.execute("""SELECT i.equipment_id,v.* FROM field_inspection_versions v
            JOIN field_inspections i USING(visit_id) WHERE visit_id=? AND (? IS NULL OR version=?)
            ORDER BY version DESC LIMIT 1""", (visit_id, version, version)).fetchone()
        if row is None:
            raise DatabaseError("INSPECTION_NOT_FOUND", "Unknown inspection or revision")
        result = dict(row)
        result["snapshot"] = json.loads(row["snapshot"])
        return result

    @staticmethod
    def _validate_review_outputs(results, photos):
        if "review_fields" in results:
            fields, outputs = results["review_fields"], results.get("values")
            if not isinstance(fields, list) or (fields and not isinstance(outputs, list)):
                raise DatabaseError("INVALID_SAMPLE_LINK", "Supply review fields and ordered export values")
            identities, positions, chunk_ids = set(), set(), set()
            for item in fields:
                try:
                    identity = (item["photo"], item["screen"], item["field"])
                    pos = item["value_index"]
                    chunk_id = item.get("b3_chunk_id")
                    valid = ((chunk_id is None or (_valid_sqlite_int(chunk_id) and chunk_id not in chunk_ids))
                             and identity[0] in photos and all(_nonblank(v) for v in identity)
                             and identity not in identities and pos not in positions
                             and _valid_sqlite_int(pos, lo=0) and pos < len(outputs)
                             and outputs[pos] == item["metadata"]["output_value"])
                except (TypeError, KeyError):
                    valid = False
                if not valid:
                    raise DatabaseError("INVALID_SAMPLE_LINK", "Review field must identify its own photo and export value")
                identities.add(identity)
                positions.add(pos)
                if chunk_id is not None:
                    chunk_ids.add(chunk_id)

    @_db_operation
    def save_inspection(self, equipment_id: int, visit_id: str, *, expected_version: int, request_key: str,
                        state: str, exam_date: str | None, photos: Sequence[str], record_pages: Sequence[int],
                        results: dict, _sample_inputs=(), _capture_policy=None) -> dict:
        """Compare-and-swap an immutable draft, confirmation or correction. A read is sufficient to re-export."""
        if not (_nonblank(visit_id) and _nonblank(request_key) and _valid_sqlite_int(expected_version, lo=0)):
            raise DatabaseError("INVALID_INSPECTION", "Supply stable visit and request IDs and expected version")
        if state not in ("confirmed", "draft") or (exam_date is None and state == "confirmed"):
            raise DatabaseError("INVALID_INSPECTION", "Confirmation requires an exam date")
        if exam_date is not None:
            exam_date = date.fromisoformat(exam_date).isoformat()
        if (not isinstance(photos, (tuple, list)) or not all(_nonblank(p) for p in photos)
                or not isinstance(record_pages, (tuple, list)) or not all(_valid_sqlite_int(p) for p in record_pages)
                or not isinstance(results, dict)):
            raise DatabaseError("INVALID_INSPECTION", "Invalid photo, page or value payload")
        payload = {"photos": list(photos), "record_pages": list(record_pages), "results": results}
        def fingerprint_for(owner_id):
            encoded = json.dumps([owner_id, expected_version, state, exam_date, payload], allow_nan=False,
                                 ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            return hashlib.sha256(encoded).hexdigest()
        fingerprint = fingerprint_for(equipment_id)
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            owner = self.equipment_detail(equipment_id)
            equipment_id = owner["equipment_id"]
            replay = self._db.execute("SELECT version,request_hash FROM field_inspection_versions "
                                      "WHERE visit_id=? AND request_key=?", (visit_id, request_key)).fetchone()
            if not replay and _capture_policy is not None and _capture_policy != self.ocr_collection_enabled():
                raise DatabaseError("COLLECTION_CHANGED", "Retry confirmation with the current collection setting")
            if replay:
                owners = self._db.execute("SELECT id FROM field_equipment WHERE id=? OR merged_into=?",
                                          (equipment_id, equipment_id))
                if not any(fingerprint_for(row[0]) == replay["request_hash"] for row in owners):
                    raise DatabaseError("REQUEST_CONFLICT", "Request key reused with different contents")
                saved = self.inspection_version(visit_id, replay["version"])
                if self.ocr_collection_enabled():
                    for sample in _sample_inputs:
                        self._store_confirmed_field(saved, *sample)
                return saved
            self._db.execute("INSERT OR IGNORE INTO field_inspections VALUES(?,?)", (visit_id, equipment_id))
            stored = self._db.execute("SELECT equipment_id FROM field_inspections WHERE visit_id=?", (visit_id,)).fetchone()
            latest = self._db.execute("SELECT version,state FROM field_latest_versions WHERE visit_id=?", (visit_id,)).fetchone()
            if stored[0] != equipment_id or expected_version != (latest["version"] if latest else 0):
                raise DatabaseError("STALE_INSPECTION", "Reload the current revision")
            if latest and latest["state"] == "confirmed" and state != "confirmed":
                raise DatabaseError("INVALID_TRANSITION", "Correct a confirmation with a new confirmed revision")
            log_id = results.get("b3_exam_log_id")
            if log_id is not None:
                if not _valid_sqlite_int(log_id) or not self._db.execute(
                    "SELECT 1 FROM exam_logs WHERE id=? AND device_id=?", (log_id, owner["legacy_id"])
                ).fetchone():
                    raise DatabaseError("INVALID_EXAM_LINK", "Legacy exam belongs to another device or is missing")
                self._db.execute("INSERT OR IGNORE INTO field_exam_links VALUES(?,?)", (visit_id, log_id))
                if not self._db.execute("SELECT 1 FROM field_exam_links WHERE visit_id=? AND exam_log_id=?",
                                        (visit_id, log_id)).fetchone():
                    raise DatabaseError("EXAM_LINK_CONFLICT", "Legacy exam already linked")
            for page in record_pages:
                if not self._db.execute("SELECT 1 FROM field_record_pages WHERE id=? AND equipment_id=?",
                                        (page, equipment_id)).fetchone():
                    raise DatabaseError("INVALID_RECORD_LINK", "Record page belongs to another device or is missing")
            payload["equipment"] = {k: owner[k] for k in ("sticker", "manufacturer_serial", "model", "name")}
            link = self._db.execute("SELECT exam_log_id FROM field_exam_links WHERE visit_id=?", (visit_id,)).fetchone()
            original_export = {}
            prior_snapshot = self.inspection_version(visit_id)["snapshot"] if latest else {}
            continuing = latest is not None and latest["state"] == "confirmed" and (
                not link or prior_snapshot["results"].get("b3_exam_log_id") == link[0])
            replaced_pages = continuing and list(record_pages) != prior_snapshot["record_pages"]
            if link:
                log = self._db.execute("SELECT * FROM exam_logs WHERE id=?", (link[0],)).fetchone()
                original_export = json.loads(log["export_snapshot_json"] or "{}")
                effective = dict(results, b3_exam_log_id=link[0])
                prior_output = prior_snapshot.get("results", {})
                # A first confirmation cannot inherit a tentative UI row over the linked B3 output.
                if (prior_output.get("b3_exam_log_id") != link[0]
                        or (latest and latest["state"] == "draft" and state == "confirmed")):
                    prior_output = {}
                effective.setdefault("photo_first", prior_output.get("photo_first", log["photo_first"]))
                effective.setdefault("values", prior_output.get("values", json.loads(log["values_json"])))
                payload["results"] = effective
                payload["export_basis_version"] = 1
                if not {"serial_no","approval_no","maker"} <= (original_export.get("record") or {}).keys() or "prev_last_exam_date" not in original_export:
                    payload["export_unavailable"] = "missing_original_output"
                else:
                    original_previous = _export_previous_date(original_export, None)
                    if "previous_override" not in effective and "previous_override" in prior_output:
                        effective["previous_override"] = prior_output["previous_override"]
                    payload["export_previous_override"] = original_previous or ""
            elif latest and latest["state"] == "confirmed":
                previous_results = prior_snapshot["results"]
                inherited = {k: previous_results[k] for k in ("values","photo_first","previous_override")
                             if k in previous_results}
                payload["results"] = {**inherited, **results}
            self._validate_review_outputs(payload["results"], photos)
            # Freeze export master values so later OCR, corrections and sticker edits cannot change a reprint.
            legacy = self._db.execute("SELECT approval_no,maker FROM devices WHERE id=?", (owner["legacy_id"],)).fetchone()
            source = dict(legacy) if legacy else {}
            if original_export.get("record"):
                source = original_export["record"]
                payload["equipment"]["manufacturer_serial"] = source.get("serial_no")
            if record_pages and (not original_export.get("record") or replaced_pages):
                row = self._db.execute("SELECT fields_json FROM field_record_pages WHERE id=?", (record_pages[-1],)).fetchone()
                source = json.loads(row[0])
                if replaced_pages:
                    payload["equipment"].update(manufacturer_serial=source["serial_no"], model=source["model_code"],
                                                name=source["device_name"])
            payload["equipment"].update({key: source.get(key, "") for key in ("approval_no", "maker")})
            if continuing and not replaced_pages:
                # Same document basis. Current directory edits must not change the confirmed CSV columns.
                payload["equipment"] = prior_snapshot["equipment"]
                payload["export_previous_override"] = prior_snapshot.get(
                    "export_previous_override", prior_snapshot["previous_exam"]["date"] or "")
                if "export_unavailable" in prior_snapshot:
                    payload["export_unavailable"] = prior_snapshot["export_unavailable"]
            if "previous_override" in payload["results"]:
                payload["export_previous_override"] = _valid_utf8_str(payload["results"]["previous_override"])
            payload["previous_exam"] = self.previous_inspection(equipment_id, exam_date, exclude_visit=visit_id)
            version = expected_version + 1
            self._db.execute("INSERT INTO field_inspection_versions VALUES(?,?,?,?,?,?,?)",
                             (visit_id, version, state, exam_date, _json(payload), request_key, fingerprint))
            saved = self.inspection_version(visit_id, version)
            if self.ocr_collection_enabled():
                for sample in _sample_inputs:
                    self._store_confirmed_field(saved, *sample)
            return saved

    @_read_snapshot
    def equipment_inspections(self, equipment_id: int) -> list[dict]:
        owner = self.equipment_detail(equipment_id)
        return [dict(r) for r in self._db.execute("""SELECT v.visit_id,v.version,v.state,v.exam_date,
                'inspection' AS source,l.exam_log_id AS b3_exam_log_id
            FROM field_latest_versions v JOIN field_inspections i USING(visit_id)
            LEFT JOIN field_exam_links l USING(visit_id) WHERE i.equipment_id=?
            UNION ALL SELECT NULL,NULL,'confirmed',e.exam_date,'legacy_exam',e.id FROM exam_logs e
            WHERE e.device_id=? AND NOT EXISTS(SELECT 1 FROM field_exam_links k JOIN field_latest_versions latest
                USING(visit_id) WHERE k.exam_log_id=e.id AND latest.state='confirmed')
            ORDER BY exam_date DESC,visit_id""", (owner["equipment_id"], owner["legacy_id"]))]

    @_read_snapshot
    def previous_inspection(self, equipment_id: int, exam_date: str | None, *, exclude_visit: str = "",
                            exclude_b3_exam_log_id: int | None = None) -> dict:
        equipment_id = self._canonical_equipment_id(equipment_id)
        candidates = [dict(r) for r in self._db.execute("""SELECT day AS date, source, ref AS id, version
            FROM field_all_date_sources WHERE equipment_id=? AND (source!='inspection' OR ref!=?)
            AND NOT(source='legacy_exam' AND ref IS ?)
            AND NOT(source='legacy_exam' AND EXISTS(SELECT 1 FROM field_exam_links k
                    WHERE k.visit_id=? AND k.exam_log_id=ref)) ORDER BY day,source,ref""",
            (equipment_id, exclude_visit, exclude_b3_exam_log_id, exclude_visit))]
        if exam_date is None:
            return {"date": None, "needs_exam_date": True, "candidates": candidates}
        cutoff = date.fromisoformat(exam_date).isoformat()
        earlier = [v for v in candidates if v["date"] < cutoff]
        day = max((v["date"] for v in earlier), default=None)
        return {"date": day, "needs_exam_date": False, "candidates": [v for v in earlier if v["date"] == day]}

    @_db_operation
    def record_candidates(self, serial: str) -> list[int]:
        return [row[0] for row in self._db.execute("""
            SELECT f.id FROM field_equipment f LEFT JOIN devices d ON d.id=f.legacy_id
            WHERE f.merged_into IS NULL AND (coalesce(d.serial_no,f.record_serial)=?
                OR (f.legacy_id IS NULL AND f.record_serial IS NULL AND EXISTS (
                    SELECT 1 FROM field_record_pages p WHERE p.equipment_id=f.id AND p.serial=?)))
            ORDER BY f.id""", (serial, serial))]

    @_db_operation
    def imported_record_page(self, file_sha: str, page_index: int) -> dict | None:
        row = self._db.execute("SELECT * FROM field_record_pages WHERE file_sha=? AND page_index=?",
                               (file_sha, page_index)).fetchone()
        return dict(row) if row else None

    @_read_snapshot
    def equipment_record_pages(self, equipment_id: int) -> list[dict]:
        equipment_id = self._canonical_equipment_id(equipment_id)
        return [dict(row) for row in self._db.execute(
            "SELECT * FROM field_record_pages WHERE equipment_id=? ORDER BY id", (equipment_id,))]

    @_db_operation
    def confirm_record_page(self, file_sha: str, page_index: int, record: DeviceRecord,
                            confirmed_dates: Sequence[str], *, equipment_id: int | None = None) -> dict:
        """Persist a reviewed page and dates. No implicit relink or overwrite of device fields."""
        if not re.fullmatch("[0-9a-f]{64}", file_sha) or not _valid_sqlite_int(page_index, lo=0):
            raise DatabaseError("INVALID_PAGE", "Invalid document digest or page index")
        serial = _valid_utf8_str(record.serial_no).strip()
        if not serial:
            raise DatabaseError("INVALID_SERIAL", "Confirm the serial before linking")
        fields = asdict(record)
        del fields["edit_equipment_id"], fields["edit_revision"], fields["edit_origin"]
        try:
            dates = sorted({date.fromisoformat(day).isoformat() for day in confirmed_dates})
        except (TypeError, ValueError) as exc:
            raise DatabaseError("INVALID_RECORD_DATE", "Expected confirmed ISO dates") from exc
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if equipment_id is not None:
                equipment_id = self._canonical_equipment_id(equipment_id)
            prior = self.imported_record_page(file_sha, page_index)
            if prior:
                if prior["serial"] != serial or equipment_id not in (None, prior["equipment_id"]):
                    raise DatabaseError("PAGE_CONFLICT", "Page already linked to a different device")
                if json.loads(prior["fields_json"]) != fields or json.loads(prior["dates_json"]) != dates:
                    raise DatabaseError("PAGE_REVISION_CONFLICT", "Reviewed page contents changed; reload the saved page")
                return prior
            if equipment_id is None:
                if self.record_candidates(serial):
                    raise DatabaseError("SELECT_EQUIPMENT", "Confirm which existing equipment owns the page")
                equipment_id = self._db.execute("INSERT INTO field_equipment(model,name) VALUES(?,?)",
                                                (record.model_code, record.device_name)).lastrowid
            owner = self.equipment_detail(equipment_id)
            if owner["manufacturer_serial"] not in (None, serial) or owner["record_serial_conflict"]:
                raise DatabaseError("EQUIPMENT_SERIAL_CONFLICT", "Resolve the manufacturer serial before attaching this page")
            if not self._db.execute("SELECT 1 FROM field_record_pages WHERE equipment_id=? AND serial=?",
                                    (equipment_id, serial)).fetchone():
                self._db.execute("""UPDATE field_equipment SET record_serial=CASE WHEN legacy_id IS NULL THEN ? END,
                    identity_revision=identity_revision+1 WHERE id=?""", (serial, equipment_id))
            self._db.execute("""INSERT INTO field_record_pages
                (file_sha,page_index,equipment_id,serial,fields_json,dates_json) VALUES(?,?,?,?,?,?)""",
                (file_sha, page_index, equipment_id, serial, _json(fields), _json(dates)))
            return self.imported_record_page(file_sha, page_index)

    def _equipment_rows(self):
        return """SELECT f.id AS equipment_id, f.identity_revision, f.sticker, f.legacy_id,
                  coalesce(d.serial_no,f.record_serial) AS manufacturer_serial,
                  (d.id IS NULL AND f.record_serial IS NULL AND EXISTS (
                      SELECT 1 FROM field_record_pages p WHERE p.equipment_id=f.id)) AS record_serial_conflict,
                  coalesce(nullif(f.model,''),
                      CASE WHEN d.is_registered=1 OR d.model_code<>'UNREGISTERED' THEN nullif(d.model_code,'') END,
                      (SELECT json_extract(p.fields_json,'$.model_code')
                      FROM field_record_pages p WHERE p.equipment_id=f.id AND trim(json_extract(p.fields_json,'$.model_code')) != ''
                      ORDER BY p.id LIMIT 1),d.model_code,'') AS model,
                  coalesce(nullif(f.name,''),nullif(d.device_name,''),(SELECT json_extract(p.fields_json,'$.device_name')
                      FROM field_record_pages p WHERE p.equipment_id=f.id AND trim(json_extract(p.fields_json,'$.device_name')) != ''
                      ORDER BY p.id LIMIT 1),'') AS name,
                  (SELECT max(day) FROM field_all_date_sources WHERE equipment_id=f.id) AS recent_exam_date,
                  (EXISTS(SELECT 1 FROM lcd_drafts l WHERE l.serial_no=d.serial_no)
                   OR EXISTS(SELECT 1 FROM field_latest_versions v JOIN field_inspections i USING(visit_id)
                             WHERE i.equipment_id=f.id AND v.state='draft')) AS has_draft
                  FROM (SELECT * FROM field_equipment WHERE merged_into IS NULL) f
                  LEFT JOIN devices d ON d.id=f.legacy_id"""

    def _canonical_equipment_id(self, equipment_id):
        row = self._db.execute("SELECT coalesce(merged_into,id) FROM field_equipment WHERE id=?",
                               (equipment_id,)).fetchone()
        if row is None:
            raise DatabaseError("EQUIPMENT_NOT_FOUND", "Unknown equipment ID")
        return row[0]

    @_db_operation
    def link_b3_equipment(self, equipment_id: int, b3_equipment_id: int, *,
                          expected_serial: str, expected_sticker: str | None,
                          expected_revision: int | None = None, expected_b3_revision: int | None = None) -> dict:
        """Manually confirm a local row and a B3-backed row refer to one physical device."""
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            keep = self.equipment_detail(equipment_id)
            source = self.equipment_detail(b3_equipment_id)
            if (keep["sticker"] != expected_sticker or not source["legacy_id"]
                    or source["manufacturer_serial"] != expected_serial):
                raise DatabaseError("STALE_EQUIPMENT", "Reload both equipment records before linking")
            target_id, old_id = keep["equipment_id"], source["equipment_id"]
            if ((expected_revision is not None and expected_revision != keep["identity_revision"]) or
                    (expected_b3_revision is not None and expected_b3_revision != source["identity_revision"])):
                raise DatabaseError("STALE_EQUIPMENT", "Reload both equipment records before linking")
            if target_id == old_id:
                return keep
            if keep["legacy_id"] is not None or source["sticker"] is not None:
                raise DatabaseError("EQUIPMENT_LINK_CONFLICT", "Resolve conflicting device identities first")
            if keep["record_serial_conflict"] or keep["manufacturer_serial"] not in (None, expected_serial):
                raise DatabaseError("EQUIPMENT_SERIAL_CONFLICT", "Resolve conflicting manufacturer serials before linking")
            self._db.execute("UPDATE field_equipment SET merged_into=? WHERE merged_into=?", (target_id, old_id))
            self._db.execute("UPDATE field_equipment SET legacy_id=NULL,merged_into=? WHERE id=?", (target_id, old_id))
            self._db.execute("""UPDATE field_equipment SET legacy_id=?,
                identity_revision=max(identity_revision,?)+1 WHERE id=?""", (source["legacy_id"],source["identity_revision"],target_id))
            self._db.execute("UPDATE field_record_pages SET equipment_id=? WHERE equipment_id=?", (target_id, old_id))
            self._db.execute("UPDATE field_inspections SET equipment_id=? WHERE equipment_id=?", (target_id, old_id))
            return self.equipment_detail(target_id)

    @_read_snapshot
    def equipment_detail(self, equipment_id: int) -> dict:
        row = self._db.execute(self._equipment_rows() + " WHERE f.id=?", (self._canonical_equipment_id(equipment_id),)).fetchone()
        if row is None:
            raise DatabaseError("EQUIPMENT_NOT_FOUND", "Unknown equipment ID")
        return dict(row)

    @_db_operation
    def find_equipment(self, sticker: str) -> dict | None:
        key = _valid_utf8_str(sticker).strip()
        if not key:
            raise DatabaseError("MISSING_STICKER", "Enter the equipment sticker number")
        row = self._db.execute(self._equipment_rows() + " WHERE f.sticker=?", (key,)).fetchone()
        return dict(row) if row else None

    @_db_operation
    def search_equipment(self, query: str = "") -> list[dict]:
        key = _valid_utf8_str(query).strip()
        rows = self._db.execute("SELECT * FROM (" + self._equipment_rows() + """)
            WHERE instr(coalesce(sticker,''),?) OR instr(coalesce(manufacturer_serial,''),?)
               OR instr(model,?) OR instr(name,?) OR (record_serial_conflict AND equipment_id IN
               (SELECT p.equipment_id FROM field_record_pages p WHERE instr(p.serial,?)))
               OR ?='' ORDER BY equipment_id""", (key,) * 6)
        return [dict(row) for row in rows]

    @_db_operation
    def create_equipment(self, sticker: str | None = None, *, model: str = "", name: str = "") -> dict:
        key = None if sticker is None else _valid_utf8_str(sticker).strip()
        if key == "":
            raise DatabaseError("MISSING_STICKER", "Use None for an unlinked device")
        with self._db:
            try:
                inserted = self._db.execute("INSERT INTO field_equipment(sticker,model,name) VALUES(?,?,?)",
                                            (key, _valid_utf8_str(model), _valid_utf8_str(name)))
            except sqlite3.IntegrityError as exc:
                raise DatabaseError("STICKER_CONFLICT", "Sticker already assigned") from exc
            return self.equipment_detail(inserted.lastrowid)

    @_db_operation
    def set_equipment_sticker(self, equipment_id: int, sticker: str, *, expected: str | None,
                              expected_revision: int | None = None) -> dict:
        """Link or correct the sticker on a selected device without changing its manufacturer serial."""
        key = _valid_utf8_str(sticker).strip()
        if not key:
            raise DatabaseError("MISSING_STICKER", "Enter the equipment sticker number")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            equipment_id = self._canonical_equipment_id(equipment_id)
            try:
                changed = self._db.execute("""UPDATE field_equipment SET sticker=?,identity_revision=identity_revision+1
                    WHERE id=? AND sticker IS ? AND (? IS NULL OR identity_revision=?)""",
                    (key,equipment_id,expected,expected_revision,expected_revision))
            except sqlite3.IntegrityError as exc:
                raise DatabaseError("STICKER_CONFLICT", "Sticker already assigned") from exc
            detail = self.equipment_detail(equipment_id)
            if not changed.rowcount:
                raise DatabaseError("STALE_EQUIPMENT", "Reload the equipment before editing")
            return detail

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    @_db_operation
    def import_approval_catalog(self, path: str | Path, *, source_version: str = "") -> int:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in (".xlsx", ".hwpx"):
            raise DatabaseError("UNSUPPORTED_CATALOG_FORMAT", f"지원하지 않는 공고 확장자: {suffix}")
        if not source_version:
            match = re.search(r"제\d{4}-\d{3}호|(?<!\d)\d{4}\.(?:0[1-9]|1[0-2])(?!\d)", path.stem)
            source_version = match[0] if match else path.stem

        count = 0
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if suffix == ".xlsx":
                self._db.execute("DELETE FROM approval_catalog")
            for entry in _catalog_entries(path):
                data = dict(asdict(entry), approval_no_norm=_approval_key(entry.approval_no), source_version=source_version)
                if suffix == ".hwpx":
                    updated = self._db.execute("""
                        UPDATE approval_catalog SET approval_no=:approval_no, approval_date=:approval_date,
                            first_approval_date=:first_approval_date, device_name=:device_name, importer=:importer,
                            manufacturer=:manufacturer, inferred_category=:inferred_category, source_version=:source_version
                        WHERE approval_no_norm=:approval_no_norm AND model_code=:model_code
                    """, data)
                    if updated.rowcount:
                        count += 1
                        continue
                self._db.execute("""
                    INSERT INTO approval_catalog (approval_no_norm, approval_no, approval_date, first_approval_date,
                        model_code, device_name, importer, manufacturer, inferred_category, source_version)
                    VALUES (:approval_no_norm, :approval_no, :approval_date, :first_approval_date, :model_code,
                        :device_name, :importer, :manufacturer, :inferred_category, :source_version)
                """, data)
                count += 1
            self._db.execute("INSERT INTO catalog_meta(key, value) VALUES ('source_version', ?) "
                             "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (source_version,))
        return count

    @_db_operation
    def get_catalog_version(self) -> str | None:
        row = self._db.execute("SELECT value FROM catalog_meta WHERE key='source_version'").fetchone()
        return row[0] if row else None

    @_db_operation
    def match_approval_catalog(
        self, approval_no: str, approval_date: str, model_code: str, maker: str = "",
    ) -> list[ApprovalCatalogEntry]:
        number, day, model = _approval_key(approval_no), _date_text(approval_date), _model_key(model_code)
        rows = self._db.execute("SELECT * FROM approval_catalog WHERE approval_no_norm=? ORDER BY id",
                                (number,)).fetchall() if number else []
        by_model = [r for r in rows if model and _model_key(r["model_code"]) == model]
        pool = by_model or rows
        by_date = [r for r in pool if day and day in (r["approval_date"], r["first_approval_date"])]
        if by_model or by_date:
            return [_entry(r) for r in _prefer_company(by_date or pool, maker)]

        date_rows = self._db.execute("""
            SELECT * FROM approval_catalog WHERE approval_date=? OR first_approval_date=? ORDER BY id
        """, (day, day)).fetchall() if day else []
        exact = [r for r in date_rows if model and _model_key(r["model_code"]) == model]
        if len(rows) > 1:
            if exact:
                return [_entry(r) for r in rows + exact]
            return [_entry(r) for r in _prefer_company(rows, maker)]
        if date_rows:
            if exact:
                return [_entry(r) for r in _prefer_company(exact, maker)]
            scores = []
            for row in date_rows:
                a = _similarity(model, _model_key(row["model_code"]))
                b = _similarity(number, row["approval_no_norm"])
                scores.append((max(a, b), min(a, b)))
            highest = max(scores)
            if highest[0] < 0.65:
                return []
            best = [r for r, score in zip(date_rows, scores) if score == highest]
        else:
            if not model or not number:
                return []
            best = [r for r in self._db.execute("SELECT * FROM approval_catalog ORDER BY id")
                    if _model_key(r["model_code"]) == model and _similarity(number, r["approval_no_norm"]) >= 0.75]
        return [_entry(r) for r in _prefer_company(best, maker)]

    @_db_operation
    def exists(self, serial_no: str) -> bool:
        row = self._db.execute("SELECT 1 FROM devices WHERE serial_no=? AND is_registered=1", (serial_no.strip(),))
        return row.fetchone() is not None

    @_db_operation
    def get_device_id(self, serial_no: str) -> int | None:
        row = self._db.execute("SELECT id FROM devices WHERE serial_no=?", (serial_no.strip(),)).fetchone()
        return row["id"] if row is not None else None

    def _device_by_serial(self, clean_serial: str, exam_date: str | None = None) -> DeviceRecord | None:
        row = self._device_row(clean_serial)
        return self._record_for_exam(row, exam_date) if row else None

    def _record_for_exam(self, row, exam_date):
        record = _record(row)
        owner = self._db.execute("SELECT id FROM field_equipment WHERE legacy_id=?", (row["id"],)).fetchone()
        if owner is None:
            return record
        earliest,latest = self._db.execute("""SELECT min(day),max(day) FROM field_all_date_sources WHERE equipment_id=?
                                  AND (? IS NULL OR day<?)""", (owner[0], exam_date, exam_date)).fetchone()
        return _editable_record(replace(record, first_exam_date=earliest, last_exam_date=latest))

    @_read_snapshot
    def get_by_serial(self, serial_no: str) -> DeviceRecord | None:
        return self._device_by_serial(serial_no.strip())

    def _device_row(self, serial):
        return self._db.execute("SELECT * FROM field_editable_devices WHERE serial_no=?", (serial,)).fetchone()

    def _ensure_device_row(self, serial, default_model_code="UNREGISTERED"):
        row = self._device_row(serial)
        if row is not None:
            return row
        now = _now()
        self._db.execute("""
            INSERT INTO devices(serial_no, model_code, device_name, maker, approval_no, approval_date,
                                acquisition_date, created_at, updated_at, is_registered)
            VALUES (?, ?, '', '', '', '', '', ?, ?, 0)
        """, (serial, default_model_code.strip() or "UNREGISTERED", now, now))
        return self._device_row(serial)

    @_db_operation
    def ensure_device(self, serial_no: str, *, default_model_code: str = "UNREGISTERED") -> DeviceRecord:
        _valid_utf8_str(serial_no, "INVALID_RECORD")
        _valid_utf8_str(default_model_code, "INVALID_RECORD")
        if not _nonblank(serial_no):
            raise DatabaseError("INVALID_RECORD", "일련번호가 비어 있음")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            return self._record_for_exam(self._ensure_device_row(serial_no.strip(), default_model_code), None)

    @_db_operation
    def list_serial_templates(self, serial_no: str) -> list[TemplateSpec]:
        rows = self._db.execute("""
            SELECT t.* FROM serial_templates t JOIN devices d ON d.id=t.device_id
            WHERE d.serial_no=? ORDER BY t.id
        """, (serial_no.strip(),))
        return [_template(row) for row in rows]

    @_db_operation
    def upsert_serial_template(self, serial_no: str, template: TemplateSpec, *,
                               bump_revision_on_change: bool = True,
                               expected_template: TemplateSpec | None = None, expect_new: bool = False) -> TemplateSpec:
        # Older editors use -1 for a template that has not yet been saved.
        if isinstance(template, TemplateSpec) and type(template.revision) is int and template.revision == -1:
            template = replace(template, revision=1)
        _validate_template(serial_no, template)
        fields = [asdict(field) for field in template.fields]
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            device_id = self._ensure_device_row(serial_no.strip())["id"]
            key = (device_id, template.template_key)
            previous = self._db.execute("""
                SELECT *
                FROM serial_templates WHERE device_id=? AND template_key=?
            """, key).fetchone()
            _check_template_base(previous, expected_template, expect_new)
            revision = template.revision
            if previous is not None:
                revision = previous["revision"]
                old_fields = json.loads(previous["fields_json"])
                counts = {f["field_key"]: f.get("caution_count", 0) for f in old_fields}
                for field in fields:
                    field["caution_count"] = max(counts.get(field["field_key"], 0), field["caution_count"])
                if bump_revision_on_change and (
                    previous["panel_mode"] != template.panel_mode or previous["canon_w"] != template.canon_w
                    or previous["canon_h"] != template.canon_h
                    or _field_geometry(old_fields) != _field_geometry(fields)
                ):
                    revision += 1
                    if not _valid_sqlite_int(revision):
                        raise DatabaseError("INVALID_TEMPLATE", "LCD template revision limit reached")
            now = _now()
            self._db.execute("""
                INSERT INTO serial_templates(device_id, template_key, revision, panel_mode, canon_w, canon_h,
                                             fields_json, ref_flat_png, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id, template_key) DO UPDATE SET
                    revision=excluded.revision, panel_mode=excluded.panel_mode, canon_w=excluded.canon_w,
                    canon_h=excluded.canon_h, fields_json=excluded.fields_json,
                    ref_flat_png=coalesce(excluded.ref_flat_png, serial_templates.ref_flat_png),
                    updated_at=excluded.updated_at
            """, (*key, revision, template.panel_mode, template.canon_w, template.canon_h, _json(fields),
                  template.ref_flat_png, now, now))
            saved = self._db.execute("SELECT * FROM serial_templates WHERE device_id=? AND template_key=?", key)
            return _template(saved.fetchone())

    @_db_operation
    def delete_serial_template(self, serial_no: str, template_key: str, *,
                               expected_template: TemplateSpec | None = None, expect_absent: bool = False) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if expected_template is not None or expect_absent:
                row = self._db.execute("""
                    SELECT t.* FROM serial_templates t JOIN devices d ON t.device_id=d.id
                    WHERE d.serial_no=? AND t.template_key=?
                """, (serial_no.strip(), template_key)).fetchone()
                if row is not None:
                    _check_template_base(row, expected_template, expect_absent)
            deleted = self._db.execute("""
                DELETE FROM serial_templates WHERE device_id=(SELECT id FROM devices WHERE serial_no=?)
                    AND template_key=?
            """, (serial_no.strip(), template_key))
            if not deleted.rowcount:
                raise DatabaseError("TEMPLATE_NOT_FOUND", "템플릿을 찾을 수 없음")

    def _exact_model_spec(self, model_code: str) -> ModelSpec | None:
        row = self._db.execute("SELECT * FROM model_specs WHERE model_code=?", (model_code,)).fetchone()
        return _spec(row) if row else None

    def _exam_category(self, record: DeviceRecord) -> DeviceCategory:
        entries = self.match_approval_catalog(record.approval_no, record.approval_date, record.model_code, record.maker)
        categories = {entry.inferred_category for entry in entries}
        number = _approval_key(record.approval_no)
        if not categories and number:
            # Even without a model-level match, the number can establish the category.
            categories = {r[0] for r in self._db.execute(
                "SELECT DISTINCT inferred_category FROM approval_catalog WHERE approval_no_norm=?", (number,)
            )}
        if not categories:
            return _category(number, record.device_name)
        return categories.pop() if len(categories) == 1 else "generic"

    @_read_snapshot
    def lookup_for_exam(self, serial_no: str) -> tuple[DeviceRecord | None, ModelSpec]:
        record = self._device_by_serial(serial_no.strip())
        if record is None:
            return None, DEFAULT_GENERIC_SPEC
        exact = self._exact_model_spec(record.model_code)
        if exact:
            return record, exact
        key = _model_key(record.model_code)
        specs = self.list_model_specs()
        for spec in specs:
            if _model_key(spec.model_code) == key:
                return record, spec
        if self._exam_category(record) == "sampling":
            return record, next(s for s in specs if s.model_code == "SAMPLING_STD")
        return record, DEFAULT_GENERIC_SPEC

    @_read_snapshot
    def resolve_exam_target(self, serial_no: str, *, model_code_hint: str = "") -> ExamTarget:
        clean_serial = serial_no.strip()
        record = self._device_by_serial(clean_serial)
        registered = self.exists(clean_serial)
        hint = model_code_hint.strip()
        category: DeviceCategory = "generic"
        spec = None
        if record is not None:
            spec = self.find_model_spec(record.model_code)
            if spec is None or not spec.has_enum_rules:
                category = self._exam_category(record)
                if spec is None and category == "sampling":
                    spec = self._exact_model_spec("SAMPLING_STD")
        if spec is None or not spec.has_enum_rules:
            spec = self.find_model_spec(hint)
        if spec is not None and spec.has_enum_rules:
            return ExamTarget(clean_serial, record, spec, registered, "enum_locked",
                              spec.allowed_screen_types, spec.category)

        model = record.model_code.strip() if record is not None else hint
        name = record.device_name.strip() if record is not None else ""
        label = DEFAULT_GENERIC_SPEC.screen_rules[0].target_label
        if model:
            description = f"{name} ({model})" if name else model
            label = f"{description} {label}"
        discovery_spec = DEFAULT_GENERIC_SPEC
        if record is not None or model:
            discovery_spec = ModelSpec("GENERIC_DEFAULT", category, (ScreenRule("generic_main", label, "number"),))
        return ExamTarget(clean_serial, record, discovery_spec, registered, "open_discovery", (), category)

    @_read_snapshot
    def search(self, query: str) -> list[DeviceRecord]:
        query = query.strip()
        if not query:
            rows = self._db.execute("SELECT * FROM field_editable_devices ORDER BY updated_at DESC, id DESC")
        else:
            rows = self._db.execute("""
                SELECT * FROM field_editable_devices
                WHERE instr(lower(serial_no), lower(:q)) OR instr(lower(model_code), lower(:q))
                   OR instr(lower(device_name), lower(:q)) OR instr(lower(maker), lower(:q))
                ORDER BY CASE WHEN serial_no=:q COLLATE NOCASE THEN 0
                              WHEN substr(serial_no, -length(:q))=:q COLLATE NOCASE THEN 1 ELSE 2 END,
                         updated_at DESC, id DESC
            """, {"q": query})
        return [self._record_for_exam(row, None) for row in rows]

    @_db_operation
    def register_device(self, record: DeviceRecord, past_dates: list[str], *,
                        overwrite_existing: bool = True) -> DeviceRecord | tuple[DeviceRecord, bool]:
        """Return the saved record, or (existing, False) when a protected registration wins."""
        if not isinstance(record, DeviceRecord) or not (_nonblank(record.serial_no) and _nonblank(record.model_code)):
            raise DatabaseError("INVALID_RECORD", "일련번호와 모델명이 필요함")
        data = asdict(record)
        edit_id, edit_revision = data.pop("edit_equipment_id"), data.pop("edit_revision")
        origin = data.pop("edit_origin")
        extra = data.pop("extra_fields")
        if (extra is not None and not _string_map(extra)) or not isinstance(past_dates, (tuple, list)):
            raise DatabaseError("INVALID_RECORD", "잘못된 기기 필드")
        for key, value in data.items():
            if key in ("first_exam_date", "last_exam_date") and value is None:
                continue
            _valid_utf8_str(value, "INVALID_RECORD")
        for key, value in (extra or {}).items():
            _valid_utf8_str(key, "INVALID_RECORD")
            _valid_utf8_str(value, "INVALID_RECORD")
        for day in past_dates:
            _valid_utf8_str(day, "INVALID_RECORD")
        data.update(serial_no=record.serial_no.strip(), model_code=record.model_code.strip(),
                    approval_date=_date_text(record.approval_date) or record.approval_date.strip(),
                    acquisition_date=_date_text(record.acquisition_date) or record.acquisition_date.strip(),
                    extra_fields_json=_json(extra) if extra is not None else None)
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            prior = self._device_row(data["serial_no"])
            if edit_id is not None or edit_revision is not None:
                # A current record may be copied under a new serial. A stale record cannot recreate its old serial.
                current = (_valid_sqlite_int(edit_id) and _valid_sqlite_int(edit_revision) and
                           self._db.execute("SELECT 1 FROM field_editable_devices WHERE edit_equipment_id=? AND edit_revision=?",
                                            (edit_id, edit_revision)).fetchone())
                if not current or (prior is not None and prior["edit_equipment_id"] != edit_id):
                    raise DatabaseError("STALE_EQUIPMENT", "Reload equipment before saving its details")
                if prior is not None:
                    saved = _record(prior)
                    current_metadata = saved.edit_origin[0]
                    offered_metadata = _metadata_digest(record)
                    if offered_metadata != current_metadata and (not origin or origin[0] != current_metadata):
                        if not origin or offered_metadata != origin[0]:
                            raise DatabaseError("STALE_EQUIPMENT", "Reload equipment before changing its metadata")
                        # A date-only edit from a stale form must preserve newer master data.
                        for name in _DEVICE_METADATA:
                            if name != "extra_fields":
                                data[name] = prior[name]
                        data["extra_fields_json"] = prior["extra_fields_json"]
            if prior is not None and prior["is_registered"] and not overwrite_existing:
                return self._record_for_exam(prior,None), False
            known = self._record_for_exam(prior, None) if prior else None
            prior_dates = (known.first_exam_date, known.last_exam_date) if known else ()
            offered = ()
            summary = (record.first_exam_date, record.last_exam_date)
            if edit_id is None:
                # Independently entered source fields may contain dates for either a new or known device.
                offered = summary
            elif prior is None and origin:
                # A copy receives newly entered dates only. Do not copy a source device's date history.
                offered = tuple(day for day, displayed in zip(summary, origin[1:], strict=True) if day != displayed)
            elif prior is None and any(summary):
                raise DatabaseError("STALE_EQUIPMENT", "Reload the source device before copying its dates")
            dates = [day for d in (*past_dates, *offered, *prior_dates)
                     if isinstance(d, str) and (day := _date_text(d, strict=True))]
            data.update(first_exam_date=min(dates, default=None), last_exam_date=max(dates, default=None), now=_now())
            self._db.execute("""
                INSERT INTO devices (serial_no, model_code, device_name, maker, approval_no, approval_date,
                    acquisition_date, first_exam_date, last_exam_date, extra_fields_json, created_at, updated_at, is_registered)
                VALUES (:serial_no, :model_code, :device_name, :maker, :approval_no, :approval_date,
                    :acquisition_date, :first_exam_date, :last_exam_date, :extra_fields_json, :now, :now, 1)
                ON CONFLICT(serial_no) DO UPDATE SET model_code=excluded.model_code, device_name=excluded.device_name,
                    maker=excluded.maker, approval_no=excluded.approval_no, approval_date=excluded.approval_date,
                    acquisition_date=excluded.acquisition_date, first_exam_date=excluded.first_exam_date,
                    last_exam_date=excluded.last_exam_date, extra_fields_json=excluded.extra_fields_json,
                    updated_at=excluded.updated_at, is_registered=1
            """, data)
            saved = self._device_row(data["serial_no"])
            observed = {d for value in (*past_dates,*offered)
                        if isinstance(value,str) and (d := _date_text(value, strict=True))}
            self._db.executemany("INSERT OR IGNORE INTO field_registered_dates VALUES(?,?)",
                                 ((saved["id"],d) for d in observed))
            return self._record_for_exam(saved,None)

    @_db_operation
    def update_serial(self, old_serial: str, new_serial: str, *, equipment_id: int | None = None,
                      expected_revision: int | None = None) -> None:
        _valid_utf8_str(old_serial, "INVALID_RECORD")
        _valid_utf8_str(new_serial, "INVALID_RECORD")
        if not (_nonblank(old_serial) and _nonblank(new_serial)):
            raise DatabaseError("INVALID_RECORD", "일련번호가 비어 있음")
        old, new = old_serial.strip(), new_serial.strip()
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if equipment_id is not None or expected_revision is not None:
                if not _valid_sqlite_int(equipment_id) or not _valid_sqlite_int(expected_revision):
                    raise DatabaseError("INVALID_REVISION", "Supply both equipment ID and revision")
                owner = self.equipment_detail(equipment_id)
                ambiguous_match = owner["record_serial_conflict"] and self._db.execute(
                    "SELECT 1 FROM field_record_pages WHERE equipment_id=? AND serial=?",
                    (owner["equipment_id"], old)).fetchone()
                if ((owner["manufacturer_serial"] != old and not ambiguous_match)
                        or owner["identity_revision"] != expected_revision):
                    raise DatabaseError("STALE_EQUIPMENT", "Reload equipment before changing manufacturer serial")
                if owner["legacy_id"] is None:
                    if old != new or ambiguous_match:
                        self._db.execute("""UPDATE field_equipment SET record_serial=?,identity_revision=identity_revision+1
                            WHERE id=?""", (new, owner["equipment_id"]))
                    return
            try:
                changed = self._db.execute("UPDATE devices SET serial_no=?, updated_at=? WHERE serial_no=?",
                                           (new, _now(), old))
            except sqlite3.IntegrityError as exc:
                if exc.sqlite_errorname == "SQLITE_CONSTRAINT_UNIQUE":
                    raise DatabaseError("DUPLICATE_SERIAL", "이미 등록된 일련번호") from exc
                raise
            if not changed.rowcount:
                raise DatabaseError("DEVICE_NOT_FOUND", "기기를 찾을 수 없음")
            if old != new:
                # Restore checks the embedded owner as well as the indexed owner.
                self._db.execute("""
                    UPDATE lcd_drafts SET serial_no=?,
                        payload=CASE WHEN NOT json_valid(payload) THEN payload
                                     WHEN json_extract(payload, '$.serial_no')=?
                                     THEN json_replace(payload, '$.serial_no', ?) ELSE payload END
                    WHERE serial_no=?
                """, (new, old, new, old))

    @_db_operation
    def list_model_specs(self) -> list[ModelSpec]:
        return [_spec(row) for row in self._db.execute("SELECT * FROM model_specs ORDER BY model_code")]

    @_db_operation
    def find_model_spec(self, model_code: str) -> ModelSpec | None:
        code = model_code.strip()
        if not code or code == "GENERIC_DEFAULT":
            return None
        exact = self._exact_model_spec(code)
        if exact is not None:
            return exact
        key = _model_key(code)
        return next((spec for spec in self.list_model_specs()
                     if spec.model_code != "GENERIC_DEFAULT" and _model_key(spec.model_code) == key), None)

    @_db_operation
    def has_model_spec(self, model_code: str) -> bool:
        return self.find_model_spec(model_code) is not None

    @_db_operation
    def upsert_model_spec(self, spec: ModelSpec) -> None:
        if not (isinstance(spec, ModelSpec) and _nonblank(spec.model_code)
                and spec.category in ("sampling", "dust", "generic")
                and isinstance(spec.screen_rules, (tuple, list)) and spec.screen_rules
                and all(_valid_rule(r) for r in spec.screen_rules)):
            raise DatabaseError("INVALID_SPEC", "모델명, 분류 또는 화면 판독 규칙이 잘못됨")
        with self._db:
            self._db.execute("""
                INSERT INTO model_specs(model_code, category, screen_rules_json, updated_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(model_code) DO UPDATE SET category=excluded.category,
                    screen_rules_json=excluded.screen_rules_json, updated_at=excluded.updated_at
            """, (spec.model_code.strip(), spec.category, _json([asdict(r) for r in spec.screen_rules]), _now()))

    @_db_operation
    def record_exam(
        self, serial_no: str, exam_date: str, photo_first: str, values: list[str], sha256_by_name: dict[str, str],
        *, edits: Sequence[ValueEdit] = (),
    ) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._insert_exam(serial_no, exam_date, photo_first, values, sha256_by_name, edits)

    def _insert_exam(self, serial_no, exam_date, photo_first, values, sha256_by_name, edits,
                     *, previous_record=None, previous_override=None):
        day = _date_text(exam_date, strict=True) if isinstance(exam_date, str) else ""
        if not (_nonblank(serial_no) and day and isinstance(photo_first, str)
                and isinstance(values, list) and all(isinstance(v, str) for v in values) and _string_map(sha256_by_name)):
            raise DatabaseError("INVALID_RECORD", "잘못된 검사 기록")
        row = self._device_row(serial_no.strip())
        if row is None:
            raise DatabaseError("DEVICE_NOT_FOUND", "기기를 찾을 수 없음")
        now = _now()
        master = previous_record or self._record_for_exam(row, day)
        snapshot = {"record": asdict(master), "prev_last_exam_date": master.last_exam_date,
                    "export_last_exam_date_override": previous_override, "formatted_values": values,
                    "photo_first": photo_first, "exam_date": day}
        self._db.execute("""
            INSERT INTO exam_logs(device_id, exam_date, photo_first, values_json, sha256_json, edits_json,
                                  created_at, export_snapshot_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (row["id"], day, photo_first, _json(values), _json(sha256_by_name),
              _json([asdict(edit) for edit in edits]), now, _json(snapshot)))
        self._update_exam_dates(row["id"], day, now)

    def _photo_batch_records(self, exams, retry_key):
        if retry_key is not None:
            payload = _json([asdict(exam) for exam in exams])
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            saved = self._db.execute(
                "SELECT request_sha256, records_json FROM photo_export_batches WHERE retry_key=?", (retry_key,)
            ).fetchone()
            if saved is not None:
                if digest != saved["request_sha256"]:
                    raise DatabaseError("RETRY_KEY_CONFLICT", "같은 재시도 식별자에 다른 검사 내용이 전달되었습니다.")
                return [_historical_record(r) if r is not None else None for r in json.loads(saved["records_json"])]

        # Freeze all previous dates before updating even the first device.
        records = [self._device_by_serial(exam.serial_no.strip(), exam.exam_date) for exam in exams]
        for exam, record in zip(exams, records):
            if record is not None:
                self._insert_exam(exam.serial_no, exam.exam_date, exam.photo_first, list(exam.values),
                                  exam.sha256_by_name, exam.edits, previous_record=record,
                                  previous_override=exam.prev_exam_override)
        if retry_key is not None:
            snapshot = _json([asdict(record) if record is not None else None for record in records])
            self._db.execute("INSERT INTO photo_export_batches(retry_key, request_sha256, records_json) "
                             "VALUES (?, ?, ?)", (retry_key, digest, snapshot))
        return records

    @_db_operation
    def export_photo_batch(
        self, exams, publish: Callable[[list[DeviceRecord | None]], Path], *, retry_key: str | None = None,
    ) -> Path:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            records = self._photo_batch_records(exams, retry_key)
            if retry_key is None:
                # Legacy exports roll back history if publishing the file fails.
                return publish(records)
        # Keyed exports can resume from the committed batch after a file error or restart.
        return publish(records)

    def _update_exam_dates(self, device_id, day, now):
        self._db.execute("""
            UPDATE devices SET first_exam_date=min(coalesce(first_exam_date, :day), :day),
                last_exam_date=max(coalesce(last_exam_date, :day), :day), updated_at=:now WHERE id=:id
        """, {"day": day, "now": now, "id": device_id})

    def _increment_caution(self, device_id, template_key, field_key):
        row = self._db.execute("""
            SELECT id, fields_json FROM serial_templates WHERE device_id=? AND template_key=?
        """, (device_id, template_key)).fetchone()
        if row is None:
            return
        fields = json.loads(row["fields_json"])
        for field in fields:
            if field["field_key"] == field_key:
                field["caution_count"] += 1
                self._db.execute("UPDATE serial_templates SET fields_json=?, updated_at=? WHERE id=?",
                                 (_json(fields), _now(), row["id"]))
                return

    def _draft_header(self, session):
        return self._db.execute(
            'SELECT serial_no, version FROM lcd_drafts WHERE session_uuid=?', (session,)
        ).fetchone()

    @_db_operation
    def save_lcd_draft(self, serial_no: str, session_uuid: str, expected_version: int,
                       payload: str, blobs: dict[str, bytes]) -> int:
        """Compare and swap a checkpoint, retaining all previously supplied blobs."""
        serial, session = _draft_key(serial_no, session_uuid)
        if not _valid_sqlite_int(expected_version, lo=0):
            raise DatabaseError('DRAFT_CONFLICT', 'Invalid expected LCD draft version')
        _valid_utf8_str(payload, 'INVALID_RECORD')
        try:
            document = json.loads(payload)
        except (ValueError, RecursionError) as exc:
            raise DatabaseError('INVALID_RECORD', 'Invalid LCD draft JSON') from exc
        if not isinstance(document, dict) or document.get('review_mode') not in ('manual', 'ai_assisted'):
            raise DatabaseError('INVALID_RECORD', 'LCD draft requires a review mode')
        mode = _valid_utf8_str(document['review_mode'], 'INVALID_RECORD')
        if not isinstance(blobs, dict):
            raise DatabaseError('INVALID_RECORD', 'Expected LCD draft blobs keyed by SHA256')
        blob_rows = []
        for digest, content in blobs.items():
            if not isinstance(content, bytes) or hashlib.sha256(content).hexdigest() != digest:
                raise DatabaseError('INVALID_RECORD', 'LCD draft blob does not match its SHA256')
            blob_rows.append((session, digest, content))

        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            if self._db.execute('SELECT 1 FROM exam_logs WHERE session_uuid=?', (session,)).fetchone():
                raise DatabaseError('DRAFT_CONFLICT', 'LCD session has already been finalized')
            version = _check_draft_version(self._draft_header(session), serial, expected_version)
            if version == 0:
                discarded = self._db.execute(
                    'SELECT version FROM lcd_discarded_versions WHERE session_uuid=?', (session,),
                ).fetchone()
                if discarded is not None:
                    # A window from before deletion must never match the new draft's version.
                    version = discarded['version']
                    self._db.execute('DELETE FROM lcd_discarded_versions WHERE session_uuid=?', (session,))
            version += 1
            if not _valid_sqlite_int(version):
                raise DatabaseError('DRAFT_CONFLICT', 'LCD draft version limit reached')
            self._db.execute('''
                INSERT INTO lcd_drafts(session_uuid, serial_no, version, payload, review_mode, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_uuid) DO UPDATE SET version=excluded.version, payload=excluded.payload,
                    review_mode=excluded.review_mode, updated_at=excluded.updated_at
            ''', (session, serial, version, payload, mode, _now()))
            self._db.executemany('''
                INSERT INTO lcd_draft_blobs(session_uuid, sha256, content) VALUES (?, ?, ?)
                ON CONFLICT(session_uuid, sha256) DO NOTHING
            ''', blob_rows)
        return version

    @_db_operation
    def load_lcd_draft(self, serial_no: str, session_uuid: str) -> tuple[int, str, dict[str, bytes]] | None:
        serial, session = _draft_key(serial_no, session_uuid)
        with self._db:
            # A concurrent writer on another connection may consume the draft.
            # Read the payload and its blob set from one SQLite snapshot.
            self._db.execute('BEGIN')
            row = self._db.execute('''
                SELECT version, payload FROM lcd_drafts WHERE serial_no=? AND session_uuid=?
            ''', (serial, session)).fetchone()
            if row is None:
                return None
            blobs = dict(self._db.execute(
                'SELECT sha256, content FROM lcd_draft_blobs WHERE session_uuid=?', (session,)
            ))
            return row['version'], row['payload'], blobs

    @_db_operation
    def list_lcd_drafts(self, serial_no: str = '') -> list[dict]:
        serial = _valid_utf8_str(serial_no, 'INVALID_RECORD').strip()
        query = 'SELECT serial_no, session_uuid, version, review_mode, updated_at FROM lcd_drafts'
        if serial:
            query += ' WHERE serial_no=?'
        rows = self._db.execute(query + ' ORDER BY updated_at DESC, session_uuid', (serial,) if serial else ())
        return [dict(row) for row in rows]

    @_db_operation
    def delete_lcd_draft(self, session_uuid: str) -> bool:
        """Discard a checkpoint and its cascading media. Return whether it existed."""
        session = _valid_utf8_str(session_uuid, 'INVALID_RECORD').strip()
        if not session:
            raise DatabaseError('INVALID_RECORD', 'LCD draft requires a session UUID')
        with self._db:
            self._db.execute('''
                INSERT INTO lcd_discarded_versions(session_uuid, version)
                SELECT session_uuid, version FROM lcd_drafts WHERE session_uuid=?
            ''', (session,))
            deleted = self._db.execute('DELETE FROM lcd_drafts WHERE session_uuid=?', (session,))
            return bool(deleted.rowcount)

    @_db_operation
    def get_pending_lcd_exam_snapshot(
        self, serial_no: str, session_uuid: str, *, export_last_exam_date_override: str | None = None,
    ) -> tuple[int, DeviceRecord, str, list[str], dict[str, str], list[str]] | None:
        row = self._db.execute("""
            SELECT l.id AS log_id, l.exam_date, l.export_state, l.export_snapshot_json, l.sha256_json,
                   l.values_json, d.* FROM exam_logs l JOIN devices d ON d.id=l.device_id
            WHERE l.session_uuid=?
        """, (session_uuid.strip(),)).fetchone()
        if row is None:
            return None
        if row["serial_no"] != serial_no.strip():
            raise DatabaseError("SESSION_CONFLICT", "다른 기기에 저장된 검사 세션")
        if row["export_state"] != "export_pending":
            return None
        snap = json.loads(row["export_snapshot_json"] or "{}")
        device = _historical_record(snap.get("record"), row)
        previous = _export_previous_date(snap, export_last_exam_date_override)
        hashes = json.loads(row["sha256_json"])
        values = snap.get("final_values")
        if values is None:
            values = {str(i): value for i, value in enumerate(json.loads(row["values_json"]))}
        return (row["log_id"], replace(device, last_exam_date=previous), row["exam_date"],
                snap.get("photo_names", list(hashes)), values, snap.get("sha256_list", list(hashes.values())))

    @_db_operation
    def get_lcd_exam_photo_first(self, exam_log_id: int) -> str:
        row = self._db.execute("SELECT photo_first FROM exam_logs WHERE id=?", (exam_log_id,)).fetchone()
        if row is None:
            raise DatabaseError("EXAM_LOG_NOT_FOUND", "검사 기록을 찾을 수 없음")
        return row["photo_first"]

    def _validate_live_fields(self, device_id, chunks, *, strict=False, expected_templates=None):
        expected = {}
        if strict and expected_templates is None:
            raise DatabaseError("STALE_REVIEW_ITEM", "판독 당시의 템플릿 정의가 필요합니다.")
        if expected_templates is not None:
            for template in expected_templates:
                if not isinstance(template, TemplateSpec) or template.template_key in expected:
                    raise DatabaseError('INVALID_TEMPLATE', 'Invalid expected LCD template set')
                expected[template.template_key] = template
        templates = {}
        photo_templates = {}
        photo_fields = {}
        for chunk in chunks:
            excluded = chunk.review_action == 'excluded'
            if excluded and not strict and expected_templates is None:
                continue
            key = chunk.template_key
            if key not in templates:
                row = self._db.execute(
                    'SELECT * FROM serial_templates WHERE device_id=? AND template_key=?', (device_id, key)
                ).fetchone()
                if row is None:
                    if strict or expected_templates is not None:
                        raise DatabaseError('STALE_REVIEW_ITEM', 'LCD template no longer exists')
                    templates[key] = None
                else:
                    current = _template(row)
                    if expected_templates is not None and (
                            key not in expected or _template_definition(current) != _template_definition(expected[key])):
                        raise DatabaseError('STALE_REVIEW_ITEM', 'LCD template definition changed')
                    templates[key] = current.revision, {f.field_key: f for f in current.fields}
            if templates[key] is None:
                continue  # Standalone repository callers may record untemplated readings.
            revision, fields = templates[key]
            field = fields.get(chunk.field_key)
            if (chunk.template_revision != revision or field is None
                    or (not excluded and not re.fullmatch(field.format_regex, chunk.final_value))
                    or (chunk.convert, chunk.export_csv, chunk.export_order) !=
                       (field.convert, field.export_csv, field.export_order)):
                raise DatabaseError('STALE_REVIEW_ITEM', '현재 템플릿과 일치하지 않는 판독값')
            if chunk.review_action == 'auto_confirmed' and field.caution_count > 0:
                raise DatabaseError('CAUTION_REQUIRES_MANUAL_REVIEW', '주의 필드는 수동 확인이 필요함')
            if strict:
                if photo_templates.setdefault(chunk.photo_index, key) != key:
                    raise DatabaseError('STALE_REVIEW_ITEM', 'Conflicting LCD templates for one photo')
                photo_fields.setdefault(chunk.photo_index, set()).add(chunk.field_key)
        for index, keys in photo_fields.items():
            _, fields = templates[photo_templates[index]]
            if keys != fields.keys():
                raise DatabaseError('STALE_REVIEW_ITEM', 'Incomplete LCD template fields for photo')

    @_db_operation
    def finalize_lcd_exam(
        self, *, session_uuid: str, serial_no: str, exam_date: str, photo_first: str,
        formatted_values: Sequence[str], sha256_by_name: dict[str, str], chunks: Sequence[ChunkReviewItem],
        ensure_unregistered: bool = True, expected_device_id: int | None = None,
        export_last_exam_date_override: str | None = None,
        draft_version: int | None = None, review_mode: str | None = None,
        excluded_photos: dict[int, str] | None = None, expected_templates: Sequence[TemplateSpec] | None = None,
        superseded_reviews: Sequence[ChunkReviewItem] = (),
    ) -> tuple[int, str | None, DeviceRecord]:
        day = _date_from_match(_DATE.fullmatch(exam_date.strip())) if isinstance(exam_date, str) else ""
        if not (day and _nonblank(session_uuid) and _nonblank(serial_no) and isinstance(photo_first, str)
                and isinstance(formatted_values, (list, tuple))
                and _string_map(sha256_by_name) and isinstance(chunks, Sequence)
                and not isinstance(chunks, (str, bytes, bytearray))):
            raise DatabaseError("INVALID_RECORD", "잘못된 LCD 검사 기록")
        values = list(formatted_values)
        if not all(_nonblank(v) and "\n" not in v and "\r" not in v for v in values):
            raise DatabaseError("INVALID_RECORD", "LCD 판독값은 비어 있지 않은 한 줄 문자열이어야 함")
        for value in (session_uuid, serial_no, photo_first, *values, *sha256_by_name, *sha256_by_name.values()):
            _valid_utf8_str(value, "INVALID_RECORD")
        if export_last_exam_date_override is not None:
            _valid_utf8_str(export_last_exam_date_override, "INVALID_RECORD")
        if expected_device_id is not None and not _valid_sqlite_int(expected_device_id):
            if type(expected_device_id) is int and expected_device_id <= 0:
                raise DatabaseError("DEVICE_SERIAL_CHANGED", "세션 중 기기 일련번호가 변경됨")
            raise DatabaseError("INVALID_RECORD", "Invalid device ID")
        chunks = tuple(chunks)
        review_rows = {}
        for chunk in chunks:
            _validate_chunk(chunk)
            key = (chunk.photo_index, chunk.field_key)
            if key in review_rows:
                raise DatabaseError("INVALID_CHUNK_READING", "Duplicate LCD field in one photo")
            review_rows[key] = (chunk.final_value, chunk.review_action, chunk.exclude_reason)
        final_values = _named_export_values(chunks, values)
        serial = serial_no.strip()
        session = session_uuid.strip()
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if expected_device_id is None:
                device = self._device_row(serial)
            else:
                device = self._db.execute("SELECT * FROM devices WHERE id=?", (expected_device_id,)).fetchone()
                if device is None or device["serial_no"] != serial:
                    raise DatabaseError("DEVICE_SERIAL_CHANGED", "세션 중 기기 일련번호가 변경됨")
            existing = self._db.execute(
                "SELECT * FROM exam_logs WHERE session_uuid=?", (session,)
            ).fetchone()
            if existing is not None:
                if device is None or existing["device_id"] != device["id"]:
                    raise DatabaseError("SESSION_CONFLICT", "다른 기기에 저장된 검사 세션")
                hashes = json.loads(existing["sha256_json"])
                snap = json.loads(existing["export_snapshot_json"] or "{}")
                saved_rows = self._db.execute("""
                    SELECT photo_index, field_key, final_value, review_action, exclude_reason
                    FROM exam_chunk_readings WHERE exam_log_id=?
                """, (existing["id"],))
                saved_review = {(i, field): (value, action, reason) for i, field, value, action, reason in saved_rows}
                if (day != existing["exam_date"] or photo_first != existing["photo_first"]
                        or saved_review != review_rows
                        or (review_mode is not None and 'review_mode' in snap and snap['review_mode'] != review_mode)
                        or (excluded_photos is not None and 'excluded_photos' in snap
                            and snap['excluded_photos'] != _snapshot_exclusions(excluded_photos))
                        or values != json.loads(existing["values_json"]) or hashes != sha256_by_name
                        or (snap.get("final_values") is not None and snap["final_values"] != final_values)
                        or list(sha256_by_name.values()) != snap.get("sha256_list", list(hashes.values()))):
                    raise DatabaseError("SESSION_CONFLICT", "동일 세션 UUID에 다른 판독 결과 확정 불가")
                previous = _export_previous_date(snap, export_last_exam_date_override)
                record = _historical_record(snap.get("record"), device)
                return existing["id"], previous, record

            draft = self._draft_header(session)
            _check_draft_version(draft, serial, draft_version)
            exclusions = _snapshot_exclusions(excluded_photos)
            if draft is not None and draft_version is None:
                raise DatabaseError("DRAFT_CONFLICT", "작성 중인 검사의 저장 버전을 확인해 주세요.")
            if review_mode is not None:
                if review_mode not in ("manual", "ai_assisted"):
                    raise DatabaseError("INVALID_REVIEW_MODE", "지원하지 않는 검수 모드입니다.")
                if review_mode == "manual" and any(c.review_action == "auto_confirmed" for c in chunks):
                    raise DatabaseError("UNCONFIRMED_VALUES", "직접 검수에서는 각 값을 사람이 확인해야 합니다.")
                photo_indices = set(range(len(sha256_by_name)))
                excluded_indices = set(excluded_photos or {})
                required = photo_indices - excluded_indices
                exported = [c for c in chunks if c.export_csv and c.review_action != "excluded"]
                if (not required or not excluded_indices <= photo_indices
                        or required != {c.photo_index for c in chunks}
                        or required != {c.photo_index for c in exported}
                        or any(c.export_csv and c.review_action == "excluded" for c in chunks)
                        or len(values) != len(exported)):
                    raise DatabaseError("UNCONFIRMED_VALUES", "사진별 필수 측정값을 확인해 주세요.")
            if device is None:
                if not ensure_unregistered:
                    raise DatabaseError("DEVICE_NOT_FOUND", "기기를 찾을 수 없음")
                device = self._ensure_device_row(serial)
            device_id = device["id"]
            self._validate_live_fields(device_id, chunks, strict=review_mode is not None,
                                       expected_templates=expected_templates)
            # Pre-review-mode positional callers retain their legacy "latest known" output contract.
            snapshot_record = self._record_for_exam(device, day if review_mode is not None else None)
            prev_last_exam_date = snapshot_record.last_exam_date
            snapshot = {"prev_last_exam_date": prev_last_exam_date, "exam_date": day,
                        "export_last_exam_date_override": export_last_exam_date_override,
                        "photo_names": list(sha256_by_name), "sha256_list": list(sha256_by_name.values()),
                        "final_values": final_values,
                        "photo_first": photo_first, "formatted_values": values, "record": asdict(snapshot_record)}
            if review_mode is not None:
                snapshot['review_mode'] = review_mode
            if review_mode is not None or excluded_photos is not None:
                snapshot['excluded_photos'] = exclusions
            now = _now()
            edits = [asdict(ValueEdit(c.photo_index, c.ai_raw_value, c.final_value, now))
                     for c in chunks if c.review_action == "edited"]
            exam_log_id = self._db.execute("""
                INSERT INTO exam_logs(device_id, exam_date, photo_first, values_json, sha256_json, edits_json,
                                      created_at, session_uuid, export_state, export_snapshot_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'export_pending', ?)
            """, (device_id, day, photo_first, _json(values), _json(sha256_by_name),
                  _json(edits), now, session, _json(snapshot))).lastrowid
            for c in chunks:
                reading_id = self._db.execute("""
                    INSERT INTO exam_chunk_readings(exam_log_id, device_id, photo_index, template_key,
                        template_revision, field_key, source_sha256, lcd_box_ltrb_json, rot_cw, gate_verdict,
                        ai_raw_value, final_value, review_action, exclude_reason, chunk_png, review_source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (exam_log_id, device_id, c.photo_index, c.template_key, c.template_revision, c.field_key,
                      c.source_sha256, _json(c.lcd_box_ltrb), c.rot_cw, c.gate_verdict, c.ai_raw_value,
                      c.final_value, c.review_action, c.exclude_reason, sqlite3.Binary(c.chunk_png_bytes),
                      None if c.review_action == "auto_confirmed" and review_mode is None
                      else _REVIEW_SOURCE[c.review_action])).lastrowid
                if c.review_action == "edited" and c.ai_raw_value != c.final_value:
                    self._db.execute("""
                        INSERT INTO human_corrections(chunk_reading_id, wrong_value, fixed_value, gate_verdict, created_at)
                        VALUES (?, ?, ?, ?, ?)
                    """, (reading_id, c.ai_raw_value, c.final_value, c.gate_verdict, now))
                    self._increment_caution(device_id, c.template_key, c.field_key)
            self._update_exam_dates(device_id, day, now)
            for item in superseded_reviews:
                _validate_chunk(item)
                if item.review_action not in ("edited", "force_approved", "excluded"):
                    raise DatabaseError("INVALID_REVIEW_HISTORY", "사람이 검수한 자료만 이력으로 남길 수 있습니다.")
                evidence = {
                    "photo_index": item.photo_index, "template_key": item.template_key,
                    "template_revision": item.template_revision, "field_key": item.field_key,
                    "source_sha256": item.source_sha256, "lcd_box_ltrb": item.lcd_box_ltrb,
                    "rot_cw": item.rot_cw, "gate_verdict": item.gate_verdict, "convert": item.convert,
                    "ai_raw_value": item.ai_raw_value, "final_value": item.final_value,
                    "review_source": _REVIEW_SOURCE[item.review_action], "exclude_reason": item.exclude_reason,
                }
                self._db.execute(
                    "INSERT INTO lcd_review_history(exam_log_id,evidence_json,chunk_png) VALUES (?,?,?)",
                    (exam_log_id, _json(evidence), item.chunk_png_bytes),
                )
            if draft is not None:
                self._db.execute('DELETE FROM lcd_drafts WHERE session_uuid=?', (session,))
            previous = _export_previous_date(snapshot, None)
            return exam_log_id, previous, self._record_for_exam(self._device_row(serial), None)

    @_db_operation
    def list_superseded_reviews(self, exam_log_id: int) -> list[dict[str, object]]:
        if not _valid_sqlite_int(exam_log_id, hi=(1 << 63) - 1):
            return []
        rows = self._db.execute("SELECT id,evidence_json FROM lcd_review_history WHERE exam_log_id=? ORDER BY id",
                                (exam_log_id,))
        return [dict(json.loads(row["evidence_json"]), id=row["id"]) for row in rows]

    @_db_operation
    def get_superseded_crop(self, history_id: int) -> bytes | None:
        if not _valid_sqlite_int(history_id, hi=(1 << 63) - 1):
            return None
        row = self._db.execute("SELECT chunk_png FROM lcd_review_history WHERE id=?", (history_id,)).fetchone()
        return row["chunk_png"] if row else None

    @_db_operation
    def mark_exam_exported(self, exam_log_id: int) -> None:
        with self._db:
            changed = self._db.execute("UPDATE exam_logs SET export_state='exported' WHERE id=?", (exam_log_id,))
            if not changed.rowcount:
                raise DatabaseError("EXAM_LOG_NOT_FOUND", "검사 기록을 찾을 수 없음")

    @_db_operation
    def list_lcd_exam_summaries(self, serial_no: str = "") -> list[LcdExamSummaryRow]:
        query = """
            SELECT l.id, l.session_uuid, d.serial_no, l.exam_date, l.photo_first, l.export_state, l.values_json
            FROM exam_logs l JOIN devices d ON d.id=l.device_id
        """
        serial = serial_no.strip()
        if serial:
            query += " WHERE d.serial_no=?"
        rows = self._db.execute(query + " ORDER BY l.exam_date DESC, l.id DESC", (serial,) if serial else ())
        return [LcdExamSummaryRow(row["id"], row["session_uuid"], row["serial_no"], row["exam_date"],
                                  row["photo_first"], row["export_state"], tuple(json.loads(row["values_json"])))
                for row in rows]

    @_db_operation
    def list_exam_chunks_metadata(self, exam_log_id: int) -> list[dict[str, object]]:
        if not _valid_sqlite_int(exam_log_id):
            raise DatabaseError("INVALID_RECORD", "Invalid exam log ID")
        rows = self._db.execute("""
            SELECT id, photo_index, template_key, template_revision, field_key, gate_verdict, ai_raw_value,
                   final_value, review_action, review_source, exclude_reason, rot_cw, lcd_box_ltrb_json, source_sha256
            FROM exam_chunk_readings WHERE exam_log_id=? ORDER BY photo_index, id
        """, (exam_log_id,))
        return [dict(row) for row in rows]

    @_db_operation
    def get_chunk_png(self, chunk_reading_id: int) -> bytes:
        if not _valid_sqlite_int(chunk_reading_id):
            raise DatabaseError("CHUNK_NOT_FOUND", "Invalid LCD chunk ID")
        row = self._db.execute("SELECT chunk_png FROM exam_chunk_readings WHERE id=?", (chunk_reading_id,)).fetchone()
        if row is None:
            raise DatabaseError("CHUNK_NOT_FOUND", "LCD 판독 이미지를 찾을 수 없음")
        return row["chunk_png"]

    @_db_operation
    def list_human_corrections(self, serial_no: str = "") -> list[HumanCorrectionRecord]:
        query = """
            SELECT h.id, h.chunk_reading_id, h.wrong_value, h.fixed_value, h.gate_verdict, h.created_at
            FROM human_corrections h
        """
        serial = serial_no.strip()
        if serial:
            query += """
                JOIN exam_chunk_readings c ON c.id=h.chunk_reading_id
                JOIN devices d ON d.id=c.device_id WHERE d.serial_no=?
            """
        rows = self._db.execute(query + " ORDER BY h.id", (serial,) if serial else ())
        return [HumanCorrectionRecord(**row) for row in rows]
