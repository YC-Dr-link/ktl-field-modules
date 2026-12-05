import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

from b3_cropper.contracts import (
    DEFAULT_GENERIC_SPEC,
    ApprovalCatalogEntry,
    B3Error,
    DeviceCategory,
    DeviceRecord,
    ExamTarget,
    ModelSpec,
    ScreenRule,
    ValueEdit,
)


class DatabaseError(B3Error):
    """SQLite repository and approval catalog parsing error."""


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
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_devices_serial ON devices(serial_no);
CREATE INDEX IF NOT EXISTS idx_devices_model ON devices(model_code);
CREATE TABLE IF NOT EXISTS exam_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, device_id INTEGER NOT NULL REFERENCES devices(id),
    exam_date TEXT NOT NULL, photo_first TEXT NOT NULL, values_json TEXT NOT NULL,
    sha256_json TEXT NOT NULL, created_at TEXT NOT NULL,
    edits_json TEXT NOT NULL DEFAULT '[]'
);
"""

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
_DATE = re.compile(r"(?<!\d)(\d{4})\s*[./-]\s*(\d{1,2})\s*[./-]\s*(\d{1,2})\.?(?!\d)")
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—−", "-"))
_ROMAN = str.maketrans(dict(zip("ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ∑", (
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "",
))))


def _date_from_match(match):
    if match:
        try:
            return date(*map(int, match.groups())).isoformat()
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


def _record(row):
    fields = {field: row[field] for field in DeviceRecord.__dataclass_fields__ if field != "extra_fields"}
    extra = row["extra_fields_json"]
    return DeviceRecord(**fields, extra_fields=json.loads(extra) if extra is not None else None)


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
        self._db = sqlite3.connect(db_path, isolation_level="IMMEDIATE")
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                columns = {row["name"] for row in self._db.execute("PRAGMA table_info(exam_logs)")}
                if "edits_json" not in columns:
                    self._db.execute("ALTER TABLE exam_logs ADD COLUMN edits_json TEXT NOT NULL DEFAULT '[]'")
                self._db.executemany(
                    "INSERT OR IGNORE INTO model_specs(model_code, category, screen_rules_json, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    [(s.model_code, s.category, _json([asdict(r) for r in s.screen_rules]), _now()) for s in _SEEDS],
                )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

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

    def get_catalog_version(self) -> str | None:
        row = self._db.execute("SELECT value FROM catalog_meta WHERE key='source_version'").fetchone()
        return row[0] if row else None

    def match_approval_catalog(
        self, approval_no: str, approval_date: str, model_code: str, maker: str = "",
    ) -> list[ApprovalCatalogEntry]:
        number, day, model = _approval_key(approval_no), _date_text(approval_date), _model_key(model_code)
        rows = self._db.execute("SELECT * FROM approval_catalog WHERE approval_no_norm=? ORDER BY id",
                                (number,)).fetchall() if number else []
        by_model = [r for r in rows if model and _model_key(r["model_code"]) == model]
        pool = by_model or rows
        by_date = [r for r in pool if day and day in (r["approval_date"], r["first_approval_date"])]
        if by_model or by_date or len(rows) > 1:
            return [_entry(r) for r in _prefer_company(by_date or pool, maker)]

        rows = self._db.execute("""
            SELECT * FROM approval_catalog WHERE approval_date=? OR first_approval_date=? ORDER BY id
        """, (day, day)).fetchall() if day else []
        if rows:
            by_model = [r for r in rows if model and _model_key(r["model_code"]) == model]
            if by_model:
                return [_entry(r) for r in _prefer_company(by_model, maker)]
            scores = []
            for row in rows:
                a = _similarity(model, _model_key(row["model_code"]))
                b = _similarity(number, row["approval_no_norm"])
                scores.append((max(a, b), min(a, b)))
            highest = max(scores)
            if highest[0] < 0.65:
                return []
            best = [r for r, score in zip(rows, scores) if score == highest]
        else:
            if not model or not number:
                return []
            best = [r for r in self._db.execute("SELECT * FROM approval_catalog ORDER BY id")
                    if _model_key(r["model_code"]) == model and _similarity(number, r["approval_no_norm"]) >= 0.75]
        return [_entry(r) for r in _prefer_company(best, maker)]

    def exists(self, serial_no: str) -> bool:
        return self._db.execute("SELECT 1 FROM devices WHERE serial_no=?", (serial_no.strip(),)).fetchone() is not None

    def _device_by_serial(self, clean_serial: str) -> DeviceRecord | None:
        row = self._db.execute("SELECT * FROM devices WHERE serial_no=?", (clean_serial,)).fetchone()
        return _record(row) if row else None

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

    def resolve_exam_target(self, serial_no: str, *, model_code_hint: str = "") -> ExamTarget:
        clean_serial = serial_no.strip()
        record = self._device_by_serial(clean_serial)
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
            return ExamTarget(clean_serial, record, spec, record is not None, "enum_locked",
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
        return ExamTarget(clean_serial, record, discovery_spec, record is not None, "open_discovery", (), category)

    def search(self, query: str) -> list[DeviceRecord]:
        query = query.strip()
        if not query:
            rows = self._db.execute("SELECT * FROM devices ORDER BY updated_at DESC, id DESC")
        else:
            rows = self._db.execute("""
                SELECT * FROM devices
                WHERE instr(lower(serial_no), lower(:q)) OR instr(lower(model_code), lower(:q))
                   OR instr(lower(device_name), lower(:q)) OR instr(lower(maker), lower(:q))
                ORDER BY CASE WHEN serial_no=:q COLLATE NOCASE THEN 0
                              WHEN substr(serial_no, -length(:q))=:q COLLATE NOCASE THEN 1 ELSE 2 END,
                         updated_at DESC, id DESC
            """, {"q": query})
        return [_record(row) for row in rows]

    def register_device(self, record: DeviceRecord, past_dates: list[str]) -> DeviceRecord:
        if not isinstance(record, DeviceRecord) or not (_nonblank(record.serial_no) and _nonblank(record.model_code)):
            raise DatabaseError("INVALID_RECORD", "일련번호와 모델명이 필요함")
        data = asdict(record)
        extra = data.pop("extra_fields")
        if (extra is not None and not _string_map(extra)) or not all(
            isinstance(data[k], str) for k in ("device_name", "maker", "approval_no", "approval_date", "acquisition_date")
        ):
            raise DatabaseError("INVALID_RECORD", "잘못된 기기 필드")
        data.update(serial_no=record.serial_no.strip(), model_code=record.model_code.strip(),
                    approval_date=_date_text(record.approval_date) or record.approval_date.strip(),
                    acquisition_date=_date_text(record.acquisition_date) or record.acquisition_date.strip(),
                    extra_fields_json=_json(extra) if extra is not None else None)
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            prior = self._db.execute("SELECT first_exam_date, last_exam_date FROM devices WHERE serial_no=?",
                                     (data["serial_no"],)).fetchone()
            dates = [day for d in (*past_dates, record.first_exam_date, record.last_exam_date, *(prior or ()))
                     if isinstance(d, str) and (day := _date_text(d, strict=True))]
            data.update(first_exam_date=min(dates, default=None), last_exam_date=max(dates, default=None), now=_now())
            self._db.execute("""
                INSERT INTO devices (serial_no, model_code, device_name, maker, approval_no, approval_date,
                    acquisition_date, first_exam_date, last_exam_date, extra_fields_json, created_at, updated_at)
                VALUES (:serial_no, :model_code, :device_name, :maker, :approval_no, :approval_date,
                    :acquisition_date, :first_exam_date, :last_exam_date, :extra_fields_json, :now, :now)
                ON CONFLICT(serial_no) DO UPDATE SET model_code=excluded.model_code, device_name=excluded.device_name,
                    maker=excluded.maker, approval_no=excluded.approval_no, approval_date=excluded.approval_date,
                    acquisition_date=excluded.acquisition_date, first_exam_date=excluded.first_exam_date,
                    last_exam_date=excluded.last_exam_date, extra_fields_json=excluded.extra_fields_json,
                    updated_at=excluded.updated_at
            """, data)
            return _record(self._db.execute("SELECT * FROM devices WHERE serial_no=?", (data["serial_no"],)).fetchone())

    def update_serial(self, old_serial: str, new_serial: str) -> None:
        if not (_nonblank(old_serial) and _nonblank(new_serial)):
            raise DatabaseError("INVALID_RECORD", "일련번호가 비어 있음")
        with self._db:
            try:
                changed = self._db.execute("UPDATE devices SET serial_no=?, updated_at=? WHERE serial_no=?",
                                           (new_serial.strip(), _now(), old_serial.strip()))
            except sqlite3.IntegrityError as exc:
                raise DatabaseError("DUPLICATE_SERIAL", "이미 등록된 일련번호") from exc
            if not changed.rowcount:
                raise DatabaseError("DEVICE_NOT_FOUND", "기기를 찾을 수 없음")

    def list_model_specs(self) -> list[ModelSpec]:
        return [_spec(row) for row in self._db.execute("SELECT * FROM model_specs ORDER BY model_code")]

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

    def has_model_spec(self, model_code: str) -> bool:
        return self.find_model_spec(model_code) is not None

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

    def record_exam(
        self, serial_no: str, exam_date: str, photo_first: str, values: list[str], sha256_by_name: dict[str, str],
        *, edits: Sequence[ValueEdit] = (),
    ) -> None:
        day = _date_text(exam_date, strict=True) if isinstance(exam_date, str) else ""
        if not (_nonblank(serial_no) and day and isinstance(photo_first, str)
                and isinstance(values, list) and all(isinstance(v, str) for v in values) and _string_map(sha256_by_name)):
            raise DatabaseError("INVALID_RECORD", "잘못된 검사 기록")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT id FROM devices WHERE serial_no=?", (serial_no.strip(),)).fetchone()
            if row is None:
                raise DatabaseError("DEVICE_NOT_FOUND", "기기를 찾을 수 없음")
            now = _now()
            self._db.execute("""
                INSERT INTO exam_logs(device_id, exam_date, photo_first, values_json, sha256_json, edits_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (row["id"], day, photo_first, _json(values), _json(sha256_by_name),
                  _json([asdict(edit) for edit in edits]), now))
            self._db.execute("""
                UPDATE devices SET first_exam_date=min(coalesce(first_exam_date, :day), :day),
                    last_exam_date=max(coalesce(last_exam_date, :day), :day), updated_at=:now WHERE id=:id
            """, {"day": day, "now": now, "id": row["id"]})
