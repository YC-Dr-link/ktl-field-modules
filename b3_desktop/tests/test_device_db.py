import ast
import json
import sqlite3
import zipfile
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from b3_cropper.contracts import (
    DEFAULT_GENERIC_SPEC, ApprovalCatalogEntry, DeviceRecord, ExamTarget, ModelSpec, ScreenRule, ValueEdit,
)
from b3_device_db import DatabaseError, SQLiteDeviceRepository


_HEADER = ("형식승인\n번호", "형식승인연월일", "기기형식", "기기명칭", "신청기관", "제조사", "비고")
_COLS = ("A", "C", "F", "G", "I", "AA", "AC")
_BAM = ("제IAMS-2020-2호", 44039, "BAM-1020∑", "합성먼지계", "합성업체가", "", "")
_IDC = ("제IAMS-2020-2호", "2021. 8. 1.", "IDC-211Ⅱ", "합성기기", "합성업체나", "", "변경(2020.07.27)")
_SAMPLER = ("제TEST-5호", "2020/01/20", "SAMPLE-X", "합성시료채취기", "합성업체다", "합성제작소", "")
_SERIES = ("제TEST-A호", "2022-7-5", "MODEL-A1", "합성계측기", "공통합성업체", "", "")


def _xml(element):
    return ET.tostring(element, encoding="utf-8")


def _xlsx(path, sheets, *, header=_HEADER):
    shared = ET.Element("sst", xmlns="urn:test:xlsx")
    for label in header:
        item = ET.SubElement(shared, "si")
        for part in (label[:2], label[2:]):
            ET.SubElement(ET.SubElement(item, "r"), "t").text = part
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/sharedStrings.xml", _xml(shared))
        for i, records in enumerate(sheets, 1):
            sheet = ET.Element("worksheet", xmlns="urn:test:xlsx")
            data = ET.SubElement(sheet, "sheetData")
            for n, values in enumerate([("합성 공고",), header, *records], 1):
                row = ET.SubElement(data, "row")
                for index, (col, value) in enumerate(zip(_COLS, values)):
                    if value == "":
                        continue
                    cell = ET.SubElement(row, "c", r=f"{col}{n}")
                    if n == 2:
                        cell.set("t", "s")
                        ET.SubElement(cell, "v").text = str(index)
                    elif isinstance(value, int):
                        ET.SubElement(cell, "v").text = str(value)
                    else:
                        cell.set("t", "inlineStr")
                        ET.SubElement(ET.SubElement(cell, "is"), "t").text = value
            archive.writestr(f"xl/worksheets/sheet{i}.xml", _xml(sheet))
    return path


def _hwpx(path, *records):
    section = ET.Element("section", xmlns="urn:test:hwpx")
    text = ET.SubElement(section, "t")
    text.text = "표 밖 합성 본문"
    table = ET.SubElement(section, "tbl")
    header = ("승인번호", "승인일자", "모델명", "품명", "상호", "제작사", "비고")
    for values in (header, *records):
        row = ET.SubElement(table, "tr")
        for value in values:
            cell = ET.SubElement(row, "tc")
            para = ET.SubElement(ET.SubElement(cell, "subList"), "p")
            for part in (value[:1], value[1:]):
                ET.SubElement(ET.SubElement(para, "run"), "t").text = part
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Contents/section0.xml", _xml(section))
    return path


@contextmanager
def _error(code):
    try:
        yield
    except DatabaseError as exc:
        assert exc.code == code
    else:
        raise AssertionError(f"예상 오류가 발생하지 않음: {code}")


def _rows(db_path, sql):
    with closing(sqlite3.connect(db_path)) as db:
        return db.execute(sql).fetchall()


def _device(serial="SN-2024-0101", model="SAMPLE-X", approval="제TEST-5호"):
    return DeviceRecord(serial, model, "합성기기", "합성업체", approval, "2020-01-20", "2021-03-15")


def test_ast_contract_isolation_and_stdlib_only():
    package = Path(__file__).resolve().parents[1] / "b3_device_db"
    stdlib = {"sqlite3", "json", "re", "zipfile", "xml.etree.ElementTree", "datetime", "difflib",
              "pathlib", "typing", "dataclasses", "hashlib", "threading"}
    contracts = {"ApprovalCatalogEntry", "B3Error", "DEFAULT_GENERIC_SPEC", "DeviceCategory",
                 "DeviceRecord", "ExamTarget", "ModelSpec", "ScreenRule", "SpecMode", "ValueEdit",
                 "ChunkReviewItem", "GateVerdictCode", "HumanCorrectionRecord", "LcdExamSummaryRow",
                 "TemplateFieldSpec", "TemplateSpec"}
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name in stdlib or alias.name.startswith("b3_device_db.")
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module == "repository"
                elif node.module == "b3_cropper.contracts":
                    assert {alias.name for alias in node.names} <= contracts
                else:
                    assert node.module in stdlib or node.module.startswith("b3_device_db.")


def test_import_xlsx_cumulative_and_hwpx_incremental_merge(tmp_path):
    db = tmp_path / "synthetic.db"
    snapshot = "SELECT * FROM approval_catalog ORDER BY id"
    with SQLiteDeviceRepository(db) as repo:
        assert repo.get_catalog_version() is None
        xlsx = _xlsx(tmp_path / "누적_2021.08.xlsx", [[_BAM, ("취소", "", "", "", "", "", "")], [_IDC, _SAMPLER]])
        assert repo.import_approval_catalog(xlsx) == 3
        assert repo.get_catalog_version() == "2021.08"
        bam = repo.match_approval_catalog(_BAM[0], "", _BAM[2])[0]
        assert (bam.approval_date, bam.manufacturer, bam.importer) == ("2020-07-27", "", _BAM[4])
        idc = repo.match_approval_catalog(_IDC[0], "", _IDC[2])[0]
        assert (idc.approval_date, idc.first_approval_date) == ("2021-08-01", "2020-07-27")
        revised = ("제 iams–2020–2 호", "2022. 7. 27.", *_IDC[2:5], "합성신규제작소", _IDC[6])
        monthly = _hwpx(tmp_path / "월간_제2022-007호.hwpx", _SERIES, revised)
        assert repo.import_approval_catalog(monthly) == 2
        assert repo.get_catalog_version() == "제2022-007호"
        assert len(_rows(db, snapshot)) == 4
        assert repo.match_approval_catalog(_BAM[0], "", _BAM[2]) == [bam]
        current = repo.match_approval_catalog(_IDC[0], "", _IDC[2])[0]
        assert (current.approval_date, current.manufacturer) == ("2022-07-27", revised[5])
        assert repo.import_approval_catalog(monthly) == 2
        saved = _rows(db, snapshot)
        assert len(saved) == 4

        broken = tmp_path / "broken.xlsx"
        broken.write_bytes(b"invalid")
        no_header = tmp_path / "no-header.hwpx"
        with zipfile.ZipFile(no_header, "w") as archive:
            archive.writestr("Contents/section0.xml", "<section><tbl><tr><tc/></tr></tbl></section>")
        partial = _xlsx(tmp_path / "partial.xlsx", [[_SAMPLER]])
        with zipfile.ZipFile(partial, "a") as archive:
            archive.writestr("xl/worksheets/sheet2.xml", "<worksheet>")
        for path, code in [(tmp_path / "other.csv", "UNSUPPORTED_CATALOG_FORMAT"),
                           (tmp_path / "missing.xlsx", "INVALID_CATALOG_FILE"), (broken, "INVALID_CATALOG_FILE"),
                           (partial, "INVALID_CATALOG_FILE"), (no_header, "INVALID_CATALOG_FILE")]:
            with _error(code):
                repo.import_approval_catalog(path)
            assert _rows(db, snapshot) == saved
            assert repo.get_catalog_version() == "제2022-007호"
        fresh = _xlsx(tmp_path / "새누적.xlsx", [[_SAMPLER]])
        assert repo.import_approval_catalog(fresh) == 1
        assert repo.get_catalog_version() == "새누적"
        assert _rows(db, "SELECT model_code FROM approval_catalog") == [(_SAMPLER[2],)]
        assert repo.import_approval_catalog(fresh, source_version="명시버전") == 1
        assert repo.get_catalog_version() == "명시버전"


@pytest.mark.parametrize("date_header", ["인증(변경)일자", "인증일자", "변경승인일자"])
def test_import_cumulative_xlsx_certification_headers_and_dates(tmp_path, date_header):
    header = ["업체명", "제품명", "모델명", "제작사", date_header, "인증서번호", "비고(최초인증일자)"]
    dates = [("2023-10-13-", "2023-10-13"), ("44039.0", "2020-07-27"), ("2007.04", "2007-04")]
    records = [
        ("합성업체", "합성계측기", "MODEL-X", "합성제작소", raw_date, f"TEST-{index}", "최초 2006.12.15")
        for index, (raw_date, _) in enumerate(dates)
    ]
    with SQLiteDeviceRepository(":memory:") as repo:
        assert repo.import_approval_catalog(_xlsx(tmp_path / "누적.xlsx", [records], header=header)) == len(records)
        for index, (_, expected_date) in enumerate(dates):
            entry, = repo.match_approval_catalog("", expected_date, "MODEL-X")
            assert (entry.approval_no, entry.approval_date, entry.first_approval_date) == (
                f"TEST-{index}", expected_date, "2006-12-15",
            )
            assert (entry.importer, entry.device_name, entry.model_code, entry.manufacturer) == (
                "합성업체", "합성계측기", "MODEL-X", "합성제작소",
            )


def test_two_tier_catalog_matching_and_candidates(tmp_path):
    second = ("제TEST-B호", _SERIES[1], "MODEL-A2", *_SERIES[3:])
    with SQLiteDeviceRepository(tmp_path / "match.db") as repo:
        repo.import_approval_catalog(_xlsx(tmp_path / "catalog.xlsx", [[_BAM, _IDC, _SERIES, second, _SAMPLER]]))
        match = repo.match_approval_catalog
        bam, = match("제 IAMS-2020-2 호", "2020/07/27", "BAM 1020")
        assert isinstance(bam, ApprovalCatalogEntry)
        assert (bam.model_code, bam.inferred_category) == ("BAM-1020∑", "dust")
        idc, = match("제AMS-2020-2호", "2020. 7. 27.", "IDC211II", "SYNTHETIC FOREIGN MAKER")
        assert (idc.approval_no, idc.model_code, idc.first_approval_date, idc.manufacturer) == (
            "제IAMS-2020-2호", "IDC-211Ⅱ", "2020-07-27", "",
        )
        assert match("제AMS-2020-2호", "", "IDC211II") == [idc]
        assert match("제TEST-5호", "2020-07-27", "IDC211II") == [idc]
        assert match("무관", "2020-07-27", "IDC211IX") == [idc]
        candidates = match("", "2022-07-05", "MODEL-A", "주식회사 공통합성업체")
        assert {entry.model_code for entry in candidates} == {"MODEL-A1", "MODEL-A2"}
        assert match("ZZZZ", "2001-01-01", "IDC211II") == []
        assert match("", "2022-07-05", "무관") == []
        assert match(_SAMPLER[0], "2020-01-20", "오독")[0].inferred_category == "sampling"
        twin = ("제TEST-C호", _SERIES[1], _SERIES[2], _SERIES[3], "합성입력사", "합성공장", "")
        repo.import_approval_catalog(_hwpx(tmp_path / "twins.hwpx", twin))
        assert len(match("", "2022-07-05", "MODELA1")) == 2
        for maker in ("(주) 합성 입력사", "주식회사 합성공장"):
            assert [r.approval_no for r in match("", "2022-07-05", "MODELA1", maker)] == [twin[0]]


def test_device_lifecycle_serial_update_and_exam_history(tmp_path):
    db = tmp_path / "devices.db"
    with SQLiteDeviceRepository(db) as repo:
        device = replace(_device(), extra_fields={"합성항목": "합성값"}, first_exam_date="2020-06-15")
        registered = repo.register_device(device, ["2023-03-02", "2022-02-30", "2021-02-01", "2019-1-1"])
        assert (registered.first_exam_date, registered.last_exam_date) == ("2019-01-01", "2023-03-02")
        assert repo.register_device(device, []) == registered
        assert repo.exists(device.serial_no)
        other = repo.register_device(_device("SYNTH-0101-X"), [])
        assert repo.search("0101") == [registered, other]
        assert repo.search("") == [other, registered]
        exact = repo.register_device(_device("0101"), [])
        assert repo.search("0101") == [exact, registered, other]
        for query in ("SAMPLE-X", "합성기기", "합성업체"):
            assert len(repo.search(query)) == 3
        assert repo.search("%") == []
        original_id, = _rows(db, "SELECT id FROM devices WHERE serial_no='SN-2024-0101'")[0]
        repo.record_exam(device.serial_no, "2024. 5. 6.", "synthetic.png", ["12.3"], {"synthetic.png": "a" * 64})
        assert repo.lookup_for_exam(device.serial_no)[0].last_exam_date == "2024-05-06"
        repo.record_exam(device.serial_no, "2018-01-02", "older.png", [], {})
        repo.update_serial("SN-2024-0101", "SN-2024-0109")
        assert not repo.exists(device.serial_no)
        moved, _ = repo.lookup_for_exam("SN-2024-0109")
        assert moved == replace(registered, serial_no="SN-2024-0109",
                                first_exam_date="2018-01-02", last_exam_date="2024-05-06")
        logs = _rows(db, """
            SELECT l.device_id, d.serial_no, l.exam_date, l.photo_first, l.values_json, l.sha256_json
            FROM exam_logs l JOIN devices d ON d.id=l.device_id ORDER BY l.id
        """)
        assert [row[:3] for row in logs] == [(original_id, moved.serial_no, d) for d in ("2024-05-06", "2018-01-02")]
        assert logs[0][3] == "synthetic.png"
        assert json.loads(logs[0][4]) == ["12.3"]
        assert json.loads(logs[0][5]) == {"synthetic.png": "a" * 64}
        with _error("DUPLICATE_SERIAL"):
            repo.update_serial(moved.serial_no, other.serial_no)
        with _error("DEVICE_NOT_FOUND"):
            repo.update_serial("missing", moved.serial_no)
        with _error("DEVICE_NOT_FOUND"):
            repo.record_exam("missing", "2021-01-01", "", [], {})
        for invalid_day in ("2021-02-29", "2007.04", "2023-10-13-"):
            with _error("INVALID_RECORD"):
                repo.record_exam(moved.serial_no, invalid_day, "", [], {})
        for invalid in (replace(device, serial_no=" "), replace(device, model_code="")):
            with _error("INVALID_RECORD"):
                repo.register_device(invalid, [])
        assert repo.lookup_for_exam(moved.serial_no)[0] == moved
        assert _rows(db, "SELECT count(*) FROM exam_logs") == [(2,)]


def test_register_device_normalizes_and_merges_dates():
    device = replace(_device(), approval_date=" 2021. 3. 10. ", acquisition_date="2022. 7. 4.")
    with SQLiteDeviceRepository(":memory:") as repo:
        first = repo.register_device(device, ["2021. 3. 10.", "1900. 2. 30.", "미상"])
        assert first == replace(device, approval_date="2021-03-10", acquisition_date="2022-07-04",
                                first_exam_date="2021-03-10", last_exam_date="2021-03-10")
        updated = repo.register_device(replace(device, approval_date=" 미확인 ", acquisition_date="   "),
                                       ["2023. 1. 2."])
        assert repo.lookup_for_exam(device.serial_no)[0] == updated == replace(
            first, approval_date="미확인", acquisition_date="", last_exam_date="2023-01-02",
        )


def test_record_exam_stores_edits_in_order(tmp_path):
    db = tmp_path / "audit.db"
    device = _device()
    edits = [ValueEdit(0, "판독값", "1.2", "2024-05-06T10:00:00Z"),
             ValueEdit(0, "1.2", "1.3", "2024-05-06T10:01:00Z")]
    with SQLiteDeviceRepository(db) as repo:
        repo.register_device(device, [])
        repo.record_exam(device.serial_no, "2024-05-06", "a.png", ["1.3"], {}, edits=edits)
        repo.record_exam(device.serial_no, "2024-05-07", "b.png", ["2"], {})
    saved, empty = _rows(db, "SELECT edits_json FROM exam_logs ORDER BY id")
    assert json.loads(saved[0]) == [
        {"photo_index": 0, "old_value": "판독값", "new_value": "1.2", "edited_at": "2024-05-06T10:00:00Z"},
        {"photo_index": 0, "old_value": "1.2", "new_value": "1.3", "edited_at": "2024-05-06T10:01:00Z"},
    ]
    assert json.loads(empty[0]) == []


def test_migrate_legacy_exam_logs(tmp_path):
    db = tmp_path / "legacy.db"
    device = _device()
    with SQLiteDeviceRepository(db) as repo:
        repo.register_device(device, [])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            DROP TABLE exam_logs;
            CREATE TABLE exam_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, device_id INTEGER NOT NULL REFERENCES devices(id),
                exam_date TEXT NOT NULL, photo_first TEXT NOT NULL, values_json TEXT NOT NULL,
                sha256_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            INSERT INTO exam_logs(device_id, exam_date, photo_first, values_json, sha256_json, created_at)
            SELECT id, '2024-01-01', 'legacy.png', '["1"]', '{}', '2024-01-01' FROM devices;
        """)
    with SQLiteDeviceRepository(db) as repo:
        repo.record_exam(device.serial_no, "2024-02-01", "next.png", ["2"], {},
                         edits=[ValueEdit(0, "1", "2", "2024-02-01")])
    with SQLiteDeviceRepository(db):
        columns = {row[1]: row for row in _rows(db, "PRAGMA table_info(exam_logs)")}
        assert columns["edits_json"][2:5] == ("TEXT", 1, "'[]'")
        old, new = _rows(db, "SELECT photo_first, values_json, edits_json FROM exam_logs ORDER BY id")
        assert old == ("legacy.png", '["1"]', "[]")
        assert json.loads(new[2]) == [{"photo_index": 0, "old_value": "1", "new_value": "2", "edited_at": "2024-02-01"}]


def test_model_specs_seed_upsert_and_generic_fallback(tmp_path):
    db = tmp_path / "specs.db"
    flow = ScreenRule("alicat", "LPM")
    custom = ModelSpec("SAMPLE-X", "generic", (ScreenRule("display", "판독값", valid_range=(0.0, 12.5)),))
    override = ModelSpec("SAMPLING_STD", "sampling", (ScreenRule("synthetic", "합성값"),))
    with SQLiteDeviceRepository(db) as repo:
        seeds = {s.model_code: s for s in repo.list_model_specs()}
        assert seeds == {
            "SAMPLING_STD": ModelSpec("SAMPLING_STD", "sampling", (ScreenRule("defender", "Avg"), flow)),
            "BAM 1020": ModelSpec("BAM 1020", "dust", (ScreenRule("bam_setup", "ABS", "x1000"),
                ScreenRule("bam_cal", "CAL MASS", "x1000"), ScreenRule("bam_conc", "Conc", "x1000"), flow)),
            "MEZUS 610": ModelSpec("MEZUS 610", "dust", (ScreenRule("mezus_density", "필름밀도", "x1000"), flow)),
        }
        assert repo.lookup_for_exam("missing") == (None, DEFAULT_GENERIC_SPEC)
        for serial, model, approval, expected in (
            ("SYNTH-A", "bam1020", "", seeds["BAM 1020"]),
            ("SYNTH-BAM", "BAM-1020∑", _BAM[0], seeds["BAM 1020"]),
            ("SYNTH-MEZUS", "MEZUS-610", "", seeds["MEZUS 610"]),
            ("SYNTH-B", "unknown", "제ASSG-X호", seeds["SAMPLING_STD"]),
            ("SYNTH-C", "unknown", "제IAMS-X호", DEFAULT_GENERIC_SPEC),
        ):
            record = repo.register_device(_device(serial, model, approval), [])
            assert repo.lookup_for_exam(serial) == (record, expected)
        record = repo.register_device(_device(), [])
        assert repo.lookup_for_exam(record.serial_no) == (record, DEFAULT_GENERIC_SPEC)
        repo.import_approval_catalog(_xlsx(tmp_path / "catalog.xlsx", [[_SAMPLER]]))
        assert repo.lookup_for_exam(record.serial_no) == (record, seeds["SAMPLING_STD"])
        incomplete = repo.register_device(
            replace(record, serial_no="SYNTH-D", model_code="미확인형식", approval_date=""), []
        )
        assert repo.lookup_for_exam(incomplete.serial_no) == (incomplete, seeds["SAMPLING_STD"])
        repo.upsert_model_spec(custom)
        repo.upsert_model_spec(override)
        assert repo.lookup_for_exam(record.serial_no) == (record, custom)
        for invalid in (replace(custom, model_code=" "), replace(custom, screen_rules=()),
                        replace(custom, screen_rules=(ScreenRule("display", ""),))):
            with _error("INVALID_SPEC"):
                repo.upsert_model_spec(invalid)
    with SQLiteDeviceRepository(db) as reopened:
        assert reopened.lookup_for_exam(record.serial_no) == (record, custom)
        assert reopened.lookup_for_exam("SYNTH-B")[1] == override
        assert len(reopened.list_model_specs()) == 4
        exact = replace(custom, model_code="BAM-1020∑")
        reopened.upsert_model_spec(exact)
        assert reopened.lookup_for_exam("SYNTH-BAM")[1] == exact
        assert _rows(db, "PRAGMA journal_mode") == [("wal",)]


def test_find_and_has_registered_model_spec():
    with SQLiteDeviceRepository(":memory:") as repo:
        bam = next(s for s in repo.list_model_specs() if s.model_code == "BAM 1020")
        for code in (" BAM 1020 ", "BAM-1020∑", "bam1020"):
            assert repo.find_model_spec(code) == bam
            assert repo.has_model_spec(code) is True
        exact = replace(bam, model_code="BAM-1020∑", screen_rules=(ScreenRule("synthetic", "합성값"),))
        repo.upsert_model_spec(exact)
        assert repo.find_model_spec("BAM-1020∑") == exact
        repo.upsert_model_spec(DEFAULT_GENERIC_SPEC)
        for code in (" GENERIC_DEFAULT ", "generic_default", "  ", "SYNTH-UNKNOWN"):
            assert repo.find_model_spec(code) is None
            assert repo.has_model_spec(code) is False


def test_model_spec_expected_unit_and_legacy_json(tmp_path):
    db = tmp_path / "synthetic.db"
    rule = ScreenRule("flow", "합성 유량", valid_range=(0.0, 10.0), expected_unit="LPM")
    spec = ModelSpec("SYNTH-FLOW", "sampling", (rule,))
    with SQLiteDeviceRepository(db) as repo:
        repo.upsert_model_spec(spec)
        with _error("INVALID_SPEC"):
            repo.upsert_model_spec(replace(spec, screen_rules=(replace(rule, expected_unit=12),)))

    legacy_rule = {"screen_type": "flow", "target_label": "합성 유량", "convert": "number", "valid_range": [0.0, 10.0]}
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO model_specs(model_code, category, screen_rules_json, updated_at) VALUES (?, ?, ?, ?)",
                     ("SYNTH-LEGACY", "sampling", json.dumps([legacy_rule]), "2020-01-01"))
    with SQLiteDeviceRepository(db) as repo:
        assert repo.find_model_spec("SYNTH-FLOW") == spec
        assert repo.find_model_spec("SYNTH-LEGACY") == ModelSpec(
            "SYNTH-LEGACY", "sampling", (replace(rule, expected_unit=""),),
        )


def test_resolve_registered_enum_takes_precedence_over_hint(tmp_path):
    with SQLiteDeviceRepository(":memory:") as repo:
        repo.import_approval_catalog(_xlsx(tmp_path / "synthetic.xlsx", [[_SAMPLER]]))
        for device, code, category, screens in (
            (_device(model="BAM-1020∑"), "BAM 1020", "dust", ("bam_setup", "bam_cal", "bam_conc", "alicat")),
            (_device(), "SAMPLING_STD", "sampling", ("defender", "alicat")),
            (replace(_device(model="SYNTH-UNKNOWN"), approval_date=""), "SAMPLING_STD", "sampling", ("defender", "alicat")),
            (_device(model="SYNTH-OTHER", approval="제ASSG-X호"), "SAMPLING_STD", "sampling", ("defender", "alicat")),
        ):
            record = repo.register_device(device, [])
            spec = repo.find_model_spec(code)
            target = repo.resolve_exam_target(f" {record.serial_no} ", model_code_hint="MEZUS 610")
            assert target == ExamTarget(record.serial_no, record, spec, True, "enum_locked", screens, category)
            assert repo.lookup_for_exam(record.serial_no) == (record, spec)


@pytest.mark.parametrize(("name", "label"), [
    (" 합성기기 ", "합성기기 (SYNTH-D) 화면 중앙 주 측정값"),
    ("  ", "SYNTH-D 화면 중앙 주 측정값"),
])
def test_resolve_registered_dust_with_and_without_enum_hint(name, label):
    with SQLiteDeviceRepository(":memory:") as repo:
        device = replace(_device(model="SYNTH-D", approval="제IAMS-X호"), device_name=name)
        record = repo.register_device(device, [])
        spec = ModelSpec("GENERIC_DEFAULT", "dust", (ScreenRule("generic_main", label),))
        for hint in ("", "SYNTH-UNKNOWN"):
            assert repo.resolve_exam_target(record.serial_no, model_code_hint=hint) == ExamTarget(
                record.serial_no, record, spec, True, "open_discovery", (), "dust",
            )
        hint_spec = repo.find_model_spec("SAMPLING_STD")
        assert repo.resolve_exam_target(record.serial_no, model_code_hint=" sampling_std ") == ExamTarget(
            record.serial_no, record, hint_spec, True, "enum_locked", ("defender", "alicat"), "sampling",
        )
        assert repo.lookup_for_exam(record.serial_no) == (record, DEFAULT_GENERIC_SPEC)


def test_resolve_conflicting_catalog_categories(tmp_path):
    dust = (_SAMPLER[0], _SAMPLER[1], "SYNTH-D", "합성먼지계", *_SAMPLER[4:])
    with SQLiteDeviceRepository(":memory:") as repo:
        repo.import_approval_catalog(_xlsx(tmp_path / "synthetic.xlsx", [[_SAMPLER, dust]]))
        record = repo.register_device(_device(model="SYNTH-UNKNOWN"), [])
        target = repo.resolve_exam_target(record.serial_no)
        assert target.spec_mode == "open_discovery"
        assert target.inferred_category == target.spec.category == "generic"
        assert repo.lookup_for_exam(record.serial_no) == (record, DEFAULT_GENERIC_SPEC)


def test_resolve_sampling_without_standard_spec(tmp_path):
    db = tmp_path / "synthetic.db"
    with SQLiteDeviceRepository(db) as repo:
        record = repo.register_device(_device(approval="제ASSG-X호"), [])
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("DELETE FROM model_specs WHERE model_code='SAMPLING_STD'")
        target = repo.resolve_exam_target(record.serial_no)
        assert target.spec_mode == "open_discovery"
        assert target.inferred_category == target.spec.category == "sampling"
        assert target.allowed_screen_types == ()


def test_resolve_unregistered_serial_with_and_without_hint():
    serial = "SYNTH-ABSENT"
    with SQLiteDeviceRepository(":memory:") as repo:
        for hint, spec in (
            ("  ", DEFAULT_GENERIC_SPEC),
            (" SYNTH-MODEL ", ModelSpec("GENERIC_DEFAULT", "generic", (
                ScreenRule("generic_main", "SYNTH-MODEL 화면 중앙 주 측정값"),
            ))),
        ):
            assert repo.resolve_exam_target(f" {serial} ", model_code_hint=hint) == ExamTarget(
                serial, None, spec, False, "open_discovery", (), "generic",
            )
        spec = repo.find_model_spec("BAM 1020")
        assert repo.resolve_exam_target(serial, model_code_hint=" bam1020 ") == ExamTarget(
            serial, None, spec, False, "enum_locked", ("bam_setup", "bam_cal", "bam_conc", "alicat"), "dust",
        )
        assert repo.lookup_for_exam(serial) == (None, DEFAULT_GENERIC_SPEC)
