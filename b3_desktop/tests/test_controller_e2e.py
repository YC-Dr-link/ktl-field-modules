import ast
import csv
import hashlib
import json
from contextlib import closing
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
import sqlite3
import sys
from unittest.mock import Mock, call
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
import pytest

import b3_controller
from b3_controller import ControllerError, ExamController
from b3_cropper import doc_cropper, photo_masker
from b3_cropper.contracts import (
    DEFAULT_GENERIC_SPEC, B3Error, DeviceRecord, LocalCrop, MaskedBatch, PageCropBundle, PhotoValue,
    SafeImage, ValueEdit,
)
from b3_device_db import SQLiteDeviceRepository
from b3_exporter import CsvTxtExporter
from b3_local_ocr import OnnxLocalOCREngine
from b3_vision_ai import AdapterVisionAI, FakeVisionAI, HarnessPolicy
from conftest import BOTTOM, BOTTOM_X, BOTTOM_Y, KEYS, SIZE, TOP, _grid, assert_clean_png, rgb


DEVICE = DeviceRecord("SN-2024-0101", "BAM 1020", "미세먼지 연속자동측정기", "(주)가나다계측",
                      "제IAMS-2020-2호", "2020-07-27", "2021-03-10")
PAST = ["2025-10-15", "2024-10-17"]
READINGS = ["0.869", "0.871", "0.8685"]
DAY = "2026-10-20"
DB_NAME = "synthetic.sqlite"
BAM_TYPES = ("bam_setup", "bam_cal", "bam_conc", "alicat")


def _scan_font(size=29):
    for candidate in (
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/gulim.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def write_scan(path, device=DEVICE):
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    font = _scan_font(29)
    xs, ys = _grid(draw, TOP, (0, .29, 1), [n / 7 for n in range(8)])
    for key, upper, lower in zip(KEYS, ys, ys[1:]):
        draw.text((xs[1] + 18, (upper + lower) // 2), getattr(device, key),
                  fill="black", font=font, anchor="lm")
    xs, ys = _grid(draw, BOTTOM, BOTTOM_X, BOTTOM_Y)
    small = _scan_font(22)
    for day, upper, lower in zip(PAST, ys[1:], ys[2:]):
        draw.text((xs[0] + 12, (upper + lower) // 2), day,
                  fill="black", font=small, anchor="lm")
    image.save(path)
    return path


def write_catalog(path, devices):
    """Create a one-sheet OOXML workbook with inline strings and no test dependency."""
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    sheet = ET.Element("worksheet", xmlns=main)
    data = ET.SubElement(sheet, "sheetData")
    rows = [("승인번호", "승인일자", "모델명", "품명", "상호", "제작사")]
    rows.extend((d.approval_no, d.approval_date, d.model_code, d.device_name, d.maker, "")
                for d in devices)
    for index, row in enumerate(rows, 1):
        cells = ET.SubElement(data, "row", r=str(index))
        for column, value in zip("ABCDEF", row):
            cell = ET.SubElement(cells, "c", r=f"{column}{index}", t="inlineStr")
            ET.SubElement(ET.SubElement(cell, "is"), "t").text = value
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", f'<Types xmlns="{package}/content-types">'
                         '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                         '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                         '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                         '</Types>')
        for rels, kind, target in (("_rels/.rels", "officeDocument", "xl/workbook.xml"),
                                   ("xl/_rels/workbook.xml.rels", "worksheet", "worksheets/sheet1.xml")):
            archive.writestr(rels, f'<Relationships xmlns="{package}/relationships">'
                             f'<Relationship Id="rId1" Type="{office}/{kind}" Target="{target}"/></Relationships>')
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{office}"><sheets>'
                         '<sheet name="합성대장" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet, encoding="utf-8"))
    return path


@pytest.fixture(scope="module")
def engine():
    try:
        return OnnxLocalOCREngine(intra_threads=2, min_confidence=.85)
    except B3Error as exc:
        if exc.code == "MODEL_NOT_FOUND":
            pytest.skip(exc.message)
        raise


@pytest.fixture
def repo(tmp_path):
    with SQLiteDeviceRepository(tmp_path / DB_NAME) as repository:
        yield repository


@pytest.fixture
def vision():
    screens = {
        f"screen_{i:02}": {"screen_type": screen, "raw_value": raw, "is_clear": i != 2}
        for i, (screen, raw) in enumerate(zip(("bam_setup", "bam_cal", "bam_conc"), READINGS))
    }
    return FakeVisionAI(past_dates_by_tag={"past_dates_p0": [(day, True) for day in PAST]},
                        screens_by_tag=screens, default_screen_value="1.0306")


@pytest.fixture
def fetcher():
    return Mock()


@pytest.fixture
def controller(engine, repo, vision, fetcher):
    return ExamController(cropper=doc_cropper, ocr=engine, repo=repo, masker=photo_masker,
                          vision=vision, exporter=CsvTxtExporter(), notice_fetcher=fetcher)


@pytest.fixture
def registered_scan(tmp_path, controller):
    catalog_device = replace(DEVICE, model_code="BAM-1020∑")
    assert controller.import_approval_catalog(write_catalog(tmp_path / "대장.xlsx", [catalog_device]),
                                              source_version="2026.10") == 1
    path = write_scan(tmp_path / "scan.png")
    result, = controller.ingest_pdf(path)
    assert result.status == "registered_new", result
    assert result.record == replace(catalog_device, first_exam_date=min(PAST), last_exam_date=max(PAST))
    assert result.past_dates == tuple(PAST)
    assert result.field_statuses == dict.fromkeys((*KEYS, "past_dates"), "auto")
    bundle, = doc_cropper.crop_document(path)
    assert result.field_crops == {
        **{crop.field_key: crop.png_bytes for crop in bundle.local_crops},
        "past_dates": bundle.ai_crops[0].clean_png_bytes,
    }
    return path


def exam_logs(tmp_path):
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        return db.execute("SELECT exam_date, photo_first, values_json, sha256_json FROM exam_logs").fetchall()


@pytest.fixture
def transport():
    return Mock()


@pytest.fixture
def adapter_controller(engine, repo, transport):
    return ExamController(
        cropper=doc_cropper, ocr=engine, repo=repo, masker=photo_masker,
        vision=AdapterVisionAI(transport, policy=HarnessPolicy(max_retries=0)), exporter=CsvTxtExporter(),
    )


@pytest.fixture
def photo_controller(repo, transport):
    return ExamController(
        cropper=doc_cropper, ocr=Mock(), repo=repo, masker=photo_masker,
        vision=AdapterVisionAI(transport, policy=HarnessPolicy(max_retries=0)), exporter=CsvTxtExporter(),
    )


@pytest.fixture
def gate_controller(photo_controller, monkeypatch):
    monkeypatch.setattr(photo_controller, "_cropper", Mock(wraps=doc_cropper))
    monkeypatch.setattr(photo_controller, "_vision", Mock(wraps=photo_controller._vision))
    return photo_controller


def _gate_png(*, stamp=False):
    image = Image.new("RGB", (80, 40), "white")
    if stamp:
        ImageDraw.Draw(image).ellipse((20, 8, 44, 32), fill="red")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(("history_stamp", "field", "field_stamp", "warnings"), [
    pytest.param(False, None, False, (), id="brand-new-empty-history"),
    pytest.param(True, None, False, ("AI_CROP_BLOCKED", "PAST_DATES_NEEDS_CHECK"), id="stamped-history"),
    pytest.param(False, "acquisition_date", True, ("AI_CROP_BLOCKED", "FIELD_NEEDS_CHECK"), id="stamped-acquisition"),
    pytest.param(False, "acquisition_date", False, ("FIELD_NEEDS_CHECK",), id="blank-acquisition"),
    pytest.param(False, "note", False, ("FIELD_NEEDS_CHECK",), id="blank-custom-field"),
    pytest.param(False, "note", True, ("AI_CROP_BLOCKED", "FIELD_NEEDS_CHECK"), id="stamped-custom-field"),
    pytest.param(True, "note", True, ("AI_CROP_BLOCKED", "PAST_DATES_NEEDS_CHECK", "FIELD_NEEDS_CHECK"),
                 id="stamped-history-and-custom-field"),
])
def test_pre_ai_gate_skips_vision(gate_controller, transport, repo, history_stamp, field, field_stamp, warnings):
    controller = gate_controller
    history_png = _gate_png(stamp=history_stamp)
    field_png = _gate_png(stamp=field_stamp)
    local = tuple(LocalCrop(key, field_png, (0, 0, 1, 1)) for key in KEYS)
    serial = next(c for c in local if c.field_key == "serial_no")
    readings = {key: (getattr(DEVICE, key), "auto") for key in KEYS if key != serial.field_key}
    history = SafeImage("past_dates_p0", history_png, hashlib.sha256(history_png).hexdigest())
    crops = [history]
    inspections = [call(history_png, kind="date_column")]
    if field == "acquisition_date":
        readings[field] = ("?", "needs_check")
        inspections.insert(0, call(field_png, kind="field"))
    elif field:
        crops.append(SafeImage(f"{field}_p0", field_png, hashlib.sha256(field_png).hexdigest()))
        inspections.append(call(field_png, kind="field"))
    controller._cropper.crop_document.return_value = [PageCropBundle(0, serial, local, tuple(crops))]
    controller._ocr.read_crops.side_effect = [{"serial_no": (DEVICE.serial_no, "auto")}, readings]

    result, = controller.ingest_pdf("synthetic.pdf")

    assert controller._cropper.inspect_crop_before_ai.call_args_list == inspections
    assert controller._vision.mock_calls == []
    transport.assert_not_called()
    assert result.warnings == warnings
    assert result.past_dates == ()
    assert result.record.first_exam_date is None and result.record.last_exam_date is None
    assert result.field_statuses["past_dates"] == ("needs_check" if history_stamp else "auto")
    if field:
        assert result.field_statuses[field] == "needs_check"
        if field == "acquisition_date":
            assert result.record.acquisition_date == ""
        else:
            assert result.record.extra_fields[field] == ""
    if warnings:
        assert result.status == "needs_check" and not repo.exists(DEVICE.serial_no)
    else:
        assert result.status == "registered_new"
        assert repo.lookup_for_exam(DEVICE.serial_no)[0] == result.record


def test_layout_mismatch_stops_before_ocr_and_vision(gate_controller, transport):
    controller = gate_controller
    controller._cropper.crop_document.return_value = [PageCropBundle(0, None, (), (), ("TABLE_LAYOUT_MISMATCH",))]

    result, = controller.ingest_pdf("synthetic.pdf")

    assert result.status == "needs_check"
    assert result.warnings == ("TABLE_LAYOUT_MISMATCH",)
    controller._ocr.read_crops.assert_not_called()
    controller._cropper.inspect_crop_before_ai.assert_not_called()
    assert controller._vision.mock_calls == []
    transport.assert_not_called()


def screen_response(screen_type, raw_value):
    return dict(screen_type=screen_type, raw_value=raw_value, is_clear=True, reason="",
                observed_label="합성 측정값", observed_unit="")


def test_registered_bam_unknown_screen_requires_confirmation(
    tmp_path, photo_controller, transport, make_photo,
):
    controller = photo_controller
    controller.confirm_device(DEVICE, PAST)
    assert controller.has_model_spec(DEVICE.model_code)
    paths = [make_photo("20261020_093000.jpg"), make_photo("20261020_093100.jpg")]
    transport.side_effect = [screen_response("bam_setup", "0.123"), screen_response("unknown", "0.456")]

    res = controller.read_exam_by_serial(DEVICE.serial_no, paths)
    assert res.target.device_registered is True
    assert res.target.spec_mode == "enum_locked"
    assert res.target.allowed_screen_types == BAM_TYPES
    assert transport.call_count == 2
    for call in transport.call_args_list:
        prompt, _, schema = call.args
        assert "bam_setup" in prompt
        assert schema["properties"]["screen_type"]["enum"] == [*BAM_TYPES, "unknown"]
    first, unknown = res.values
    assert first.status == "auto" and first.matched_screen_type == "bam_setup"
    assert (unknown.status, unknown.reason) == ("needs_check", "UNKNOWN_SCREEN_TYPE")

    path = tmp_path / "confirmed.csv"
    with pytest.raises(ControllerError) as blocked:
        controller.finalize_and_export(DEVICE.serial_no, DAY, res.batch, res.values, path)
    assert blocked.value.code == "UNCONFIRMED_VALUES"
    assert not path.exists() and exam_logs(tmp_path) == []
    confirmed = (first, replace(unknown, status="confirmed"))
    controller.finalize_and_export(DEVICE.serial_no, DAY, res.batch, confirmed, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.reader(stream)
    assert row[-2:] == ["123", "456"]
    assert len(exam_logs(tmp_path)) == 1


def test_registered_dust_device_without_spec_exports_discovered_value(
    tmp_path, photo_controller, transport, make_photo,
):
    controller = photo_controller
    device = replace(DEVICE, serial_no="SN-IDC-01", model_code="IDC-211Ⅱ",
                     maker="합성 제작사", approval_no="SYNTH-IDC-01")
    controller.confirm_device(device, PAST)
    assert not controller.has_model_spec(device.model_code)
    transport.return_value = dict(screen_response("synthetic_dust", "12.34"), has_multiple_candidates=False)

    res = controller.read_exam_by_serial(device.serial_no, [make_photo("20261020_093000.jpg")])
    assert res.target.device_registered is True
    assert res.target.record.model_code == device.model_code
    assert res.target.spec_mode == "open_discovery"
    assert res.target.allowed_screen_types == ()
    assert res.target.inferred_category == "dust"
    transport.assert_called_once()
    prompt, _, schema = transport.call_args.args
    assert device.model_code in prompt
    assert "enum" not in schema["properties"]["screen_type"]
    value, = res.values
    assert (value.matched_screen_type, value.status) == ("synthetic_dust", "auto")
    path = controller.finalize_and_export(device.serial_no, DAY, res.batch, res.values, tmp_path / "dust.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["20261020093000", max(PAST), device.approval_no, device.maker, device.serial_no, "12.34"]
        ]
    assert controller.prepare_session(device.serial_no)[0].last_exam_date == DAY


@pytest.mark.parametrize(("hint", "mode", "screen_type", "formatted"), [
    ("", "open_discovery", "synthetic_display", "0.123"),
    ("BAM 1020", "enum_locked", "bam_cal", "123"),
])
def test_unregistered_serial_routes_by_hint_and_exports_without_registration(
    tmp_path, photo_controller, transport, make_photo, hint, mode, screen_type, formatted,
):
    controller = photo_controller
    serial = "SN-SYNTH-UNREGISTERED"
    response = screen_response(screen_type, "0.123")
    if not hint:
        response["has_multiple_candidates"] = False
    transport.return_value = response
    res = controller.read_exam_by_serial(serial, [make_photo("20261020_093000.jpg")], model_code_hint=hint)
    assert res.target.device_registered is False and res.target.record is None
    assert res.target.spec_mode == mode
    assert res.target.allowed_screen_types == (BAM_TYPES if hint else ())
    transport.assert_called_once()
    _, _, schema = transport.call_args.args
    field = schema["properties"]["screen_type"]
    if hint:
        assert field["enum"] == [*BAM_TYPES, "unknown"]
    else:
        assert "enum" not in field
    path = controller.finalize_and_export(serial, DAY, res.batch, res.values, tmp_path / "unregistered.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [["20261020093000", "", "", "", serial, formatted]]
    assert controller.search_devices(serial) == [] and exam_logs(tmp_path) == []


@pytest.mark.parametrize("direct_timeout", [False, True], ids=["transport-timeout", "client-timeout"])
def test_past_dates_timeout_requires_review_before_registration(
    tmp_path, adapter_controller, transport, repo, monkeypatch, direct_timeout,
):
    controller = adapter_controller
    controller.import_approval_catalog(write_catalog(tmp_path / "catalog.xlsx", [DEVICE]))
    if direct_timeout:
        monkeypatch.setattr(controller._vision, "read_past_dates", Mock(side_effect=TimeoutError))
    else:
        transport.side_effect = TimeoutError
    result, = controller.ingest_pdf(write_scan(tmp_path / "scan.png"))
    assert result.status == "needs_check"
    assert result.warnings == ("PAST_DATES_NEEDS_CHECK",)
    assert result.field_statuses["past_dates"] == "needs_check"
    assert result.past_dates == () and result.record.first_exam_date is None
    assert not repo.exists(DEVICE.serial_no)
    if not direct_timeout:
        transport.assert_called_once()
        assert "dates" in transport.call_args.args[2]["properties"]


@pytest.mark.parametrize("registered", [False, True])
def test_resolve_exam_target_with_lookup_only_repository(photo_controller, repo, registered, monkeypatch):
    controller = photo_controller
    if registered:
        repo.register_device(DEVICE, PAST)
    record, spec = repo.lookup_for_exam(DEVICE.serial_no)
    legacy = Mock(spec_set=["lookup_for_exam"])
    legacy.lookup_for_exam.return_value = record, spec
    monkeypatch.setattr(controller, "_repo", legacy)
    target = controller.resolve_exam_target(DEVICE.serial_no)
    legacy.lookup_for_exam.assert_called_once_with(DEVICE.serial_no)
    assert (target.serial_no, target.record, target.spec) == (DEVICE.serial_no, record, spec)
    assert target.device_registered is registered
    assert target.spec_mode == ("enum_locked" if registered else "open_discovery")
    assert target.allowed_screen_types == (BAM_TYPES if registered else ())
    assert target.inferred_category == spec.category


def test_ast_controller_imports_zero_sibling_implementations():
    package = Path(b3_controller.__file__).parent
    network = {"urllib", "http", "socket", "requests", "httpx"}
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module in {
                        "protocols", "service", "lcd_session", "draft", "api_keys", "review_samples",
                    }
                    continue
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                assert name == "b3_cropper.contracts" or root in sys.stdlib_module_names - network, (
                    path, node.lineno, name
                )


def test_e2e_new_device_ingest_catalog_auto_fix_and_reingest_skip(
    controller, registered_scan, engine, vision, monkeypatch,
):
    saved, = controller.search_devices(DEVICE.serial_no)
    assert saved.last_exam_date == "2025-10-15"
    assert vision.calls == [("read_past_dates", "past_dates_p0", "")]
    before = len(vision.calls)
    read = Mock(wraps=engine.read_crops)
    infer = Mock(wraps=engine._session.run)
    monkeypatch.setattr(engine, "read_crops", read)
    monkeypatch.setattr(engine._session, "run", infer)
    result, = controller.ingest_pdf(registered_scan)
    assert (result.status, result.record) == ("skipped_existing", saved)
    assert len(vision.calls) == before
    read.assert_called_once()
    crop, = read.call_args.args[0]
    assert result.field_crops == {"serial_no": crop.png_bytes}
    assert result.field_statuses == {"serial_no": "auto"}
    assert crop.field_key == "serial_no" and read.call_args.kwargs == {"only": {"serial_no"}}
    infer.assert_called_once()


def test_e2e_catalog_candidates_and_confirm_device(tmp_path, controller, repo):
    devices = [replace(DEVICE, model_code=f"MODEL-X{i}", approval_no=f"제TEST-X{i}호") for i in (1, 2)]
    assert controller.import_approval_catalog(write_catalog(tmp_path / "series.xlsx", devices)) == 2
    scan = write_scan(tmp_path / "series.png", replace(DEVICE, model_code="MODEL-X", approval_no=""))
    result, = controller.ingest_pdf(scan)
    assert result.status == "needs_check" and "MULTIPLE_CATALOG_CANDIDATES" in result.warnings
    assert [entry.model_code for entry in result.catalog_candidates] == ["MODEL-X1", "MODEL-X2"]
    assert not repo.exists(DEVICE.serial_no)
    saved = controller.confirm_device(result.record, selected_candidate=result.catalog_candidates[1])
    assert saved == replace(devices[1], first_exam_date=min(PAST), last_exam_date=max(PAST))
    assert controller.prepare_session(DEVICE.serial_no)[0] == saved


def test_e2e_exam_photos_masking_x1000_export_and_history_update(
    tmp_path, registered_scan, controller, vision, make_photo, fetcher,
):
    serial = DEVICE.serial_no
    record, spec = controller.prepare_session(serial)
    assert record.model_code == "BAM-1020∑"
    assert record.last_exam_date == "2025-10-15" and spec.model_code == "BAM 1020"
    paths = [make_photo(f"20261020_09{minute}00.jpg", stamp=f"2026:10:20 09:{minute}:00", metadata=True)
             for minute in ("32", "30", "31")]
    batch, values = controller.read_exam_photos(paths, spec)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert batch.sha256_by_name == hashes and batch.photo_first == "20261020093000"
    for screen, path in zip(batch.screens, sorted(paths), strict=True):
        assert screen.source_sha256 == hashes[path.name]
        with Image.open(path) as source:
            assert source.getexif()[315] == "SYNTH-ARTIST"
        before = rgb(path.read_bytes())
        height, width = before.shape[:2]
        corner = (slice(height * 84 // 100, None), slice(0, width * 48 // 100))
        assert before[corner].max() == 255
        assert_clean_png(screen.clean_png_bytes)
        assert rgb(screen.clean_png_bytes)[corner].max() == 0
    assert vision.calls[-3:] == [("read_screens", f"screen_{i:02}", spec.model_code) for i in range(3)]
    assert [v.raw_value for v in values] == READINGS
    assert [v.convert for v in values] == ["x1000"] * 3
    assert [v.status for v in values] == ["auto", "auto", "needs_check"]

    target = tmp_path / "exam.csv"
    with pytest.raises(ControllerError) as blocked:
        controller.finalize_and_export(serial, DAY, batch, values, target)
    assert blocked.value.code == "UNCONFIRMED_VALUES"
    assert not target.exists() and exam_logs(tmp_path) == []
    values[2] = replace(values[2], status="confirmed")
    assert controller.finalize_and_export(serial, DAY, batch, values, target, fmt="csv") == target
    assert target.read_text(encoding="utf-8-sig").splitlines() == [
        "20261020093000,2025-10-15,제IAMS-2020-2호,(주)가나다계측,SN-2024-0101,869,871,869"
    ]
    assert controller.prepare_session(serial)[0].last_exam_date == DAY
    (day, first, formatted, digests), = exam_logs(tmp_path)
    assert (day, first, json.loads(formatted), json.loads(digests)) == (
        DAY, batch.photo_first, ["869", "871", "869"], hashes
    )
    fetcher.assert_not_called()


def test_e2e_unregistered_device_generic_fallback_and_manual_notice_check(
    tmp_path, controller, vision, make_photo, fetcher,
):
    serial = "SN-TEMP-9999"
    record, spec = controller.prepare_session(serial)
    assert (record, spec) == (None, DEFAULT_GENERIC_SPEC)
    vision.screens_by_tag.clear()
    batch, values = controller.read_exam_photos([make_photo("20261020_093000.jpg", metadata=True)], spec)
    assert [(v.raw_value, v.convert, v.status) for v in values] == [("1.0306", "number", "auto")]
    target = controller.finalize_and_export(serial, DAY, batch, values, tmp_path / "generic.csv")
    assert target.read_text(encoding="utf-8-sig").splitlines() == ["20261020093000,,,,SN-TEMP-9999,1.0306"]
    assert exam_logs(tmp_path) == [] and controller.search_devices(serial) == []
    fetcher.assert_not_called()
    fetcher.return_value = "이전 2026. 9 / 신규 2026.11"
    assert "2026.11" in controller.check_catalog_notice(notice_url="synthetic", timeout_sec=.5)
    fetcher.assert_called_once_with("synthetic", .5)
    controller.import_approval_catalog(write_catalog(tmp_path / "notice.xlsx", [DEVICE]), source_version="2026.11")
    assert controller.check_catalog_notice() is None
    fetcher.return_value = "신규 공고 제 2026-009호"
    assert "제2026-009호" in controller.check_catalog_notice()
    fetcher.return_value = "2026.13"
    assert controller.check_catalog_notice() is None
    for error in (TimeoutError(), OSError(), ValueError()):
        fetcher.side_effect = error
        assert controller.check_catalog_notice() is None


def test_catalog_repairs_low_confidence_fields_and_preserves_custom_ai_field(
    tmp_path, controller, vision, repo,
):
    # An empty printed device name always produces a real low-confidence OCR result.
    scan = write_scan(tmp_path / "incomplete.png", replace(DEVICE, device_name="", maker=""))
    preset_path = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    preset["preset_id"] = "synthetic"
    crops = preset["tables"]["top"]["crops"]
    crops[-1]["route"] = "ai"
    crops.append(dict(crops[-1], key="custom_p3_note"))
    doc_cropper.save_preset(preset, tmp_path)
    vision.fields_by_tag.update(acquisition_date_p0=(DEVICE.acquisition_date, True),
                                custom_p3_note_p0=("합성 메모", True))

    def ingest():
        result, = controller.ingest_pdf(scan, "synthetic", user_dir=tmp_path)
        return result

    draft = ingest()
    assert draft.record.device_name == "" and "FIELD_NEEDS_CHECK" in draft.warnings
    assert draft.status == "needs_check" and not repo.exists(DEVICE.serial_no)
    assert draft.field_statuses["device_name"] in ("needs_check", "failed")
    assert controller.import_approval_catalog(write_catalog(tmp_path / "repair.xlsx", [DEVICE])) == 1
    vision.fields_by_tag["acquisition_date_p0"] = ("", False)
    vision.past_dates_by_tag["past_dates_p0"].append(("?", False))
    draft = ingest()
    assert draft.record.device_name == DEVICE.device_name and draft.status == "needs_check"
    assert {"FIELD_NEEDS_CHECK", "PAST_DATES_NEEDS_CHECK"} <= set(draft.warnings)
    assert all(draft.field_statuses[name] == "auto" for name in KEYS[:5])
    assert draft.field_statuses["past_dates"] == draft.field_statuses["acquisition_date"] == "needs_check"
    assert draft.past_dates == tuple(PAST)
    bundle, = doc_cropper.crop_document(scan, "synthetic", user_dir=tmp_path)
    expected_crops = {crop.field_key: crop.png_bytes for crop in bundle.local_crops}
    expected_crops.update({crop.tag.removesuffix("_p0"): crop.clean_png_bytes for crop in bundle.ai_crops})
    assert draft.field_crops == expected_crops
    assert not repo.exists(DEVICE.serial_no)
    vision.past_dates_by_tag["past_dates_p0"].pop()
    vision.fields_by_tag["acquisition_date_p0"] = (DEVICE.acquisition_date, True)
    result = ingest()
    assert result.status == "registered_new" and not result.warnings
    assert result.record == replace(DEVICE, extra_fields={"custom_p3_note": "합성 메모"},
                                    first_exam_date=min(PAST), last_exam_date=max(PAST))
    assert ("read_field_crop", "custom_p3_note_p0", "custom_p3_note") in vision.calls


def test_multi_page_pdf_skips_missing_table_and_empty_serial(tmp_path, controller, vision):
    path = tmp_path / "scans.pdf"
    no_key = write_scan(tmp_path / "empty.png", replace(DEVICE, serial_no=""))
    with Image.open(no_key) as table:
        Image.new("RGB", SIZE, "white").save(path, save_all=True, append_images=[table],
                                              resolution=200, quality=98, subsampling=0)
    # Keep the empty key's left edge clear of the printed divider after PDF rasterization.
    builtin = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    preset = json.loads(builtin.read_text(encoding="utf-8"))
    key = next(crop for crop in preset["tables"]["top"]["crops"] if crop.get("is_key"))
    key["rel_box"][0] = .32
    custom = tmp_path / "inset.json"
    custom.write_text(json.dumps(preset), encoding="utf-8")
    results = controller.ingest_pdf(path, custom)
    assert [(p.page_index, p.status, p.serial_no, p.warnings) for p in results] == [
        (0, "needs_check", None, ("TABLE_NOT_FOUND",)),
        (1, "needs_check", None, ("EMPTY_SERIAL",)),
    ]
    assert vision.calls == []


@pytest.mark.parametrize(("day", "values", "code"), [
    (DAY, [], "UNCONFIRMED_VALUES"),
    (DAY, [("bad", "number"), PhotoValue(1, "", "number", "failed")], "UNCONFIRMED_VALUES"),
    ("2026-02-29", [("1", "number")], "INVALID_EXAM_DATE"),
    ("2026-10", [("1", "number")], "INVALID_EXAM_DATE"),
])
def test_invalid_finalization_preserves_export_and_history(
    tmp_path, controller, repo, make_photo, day, values, code,
):
    repo.register_device(DEVICE, PAST)
    record, spec = controller.prepare_session(DEVICE.serial_no)
    batch, _ = controller.read_exam_photos([make_photo("20261020_093000.jpg")], spec)
    target = tmp_path / "result.csv"
    target.write_bytes(b"previous export")
    with pytest.raises(ControllerError) as error:
        controller.finalize_and_export(DEVICE.serial_no, day, batch, values, target)
    assert error.value.code == code
    assert target.read_bytes() == b"previous export" and exam_logs(tmp_path) == []
    assert controller.prepare_session(DEVICE.serial_no)[0] == record


@pytest.mark.parametrize(("local_day", "local_status", "ai_day", "expected_day", "warning"), [
    ("2021. 3. 10.", "auto", None, "2021-03-10", None),
    ("2021. 3. 10.", "needs_check", "2022-05-01", "2022-05-01", None),
    ("2021-02-29", "auto", "2020-02-29", "2020-02-29", "DATE_ORDER_MISMATCH"),
    ("필기", "failed", "2024-10-18", "2024-10-18", "DATE_ORDER_MISMATCH"),
    ("필기", "failed", "판독 불가", "판독 불가", "FIELD_NEEDS_CHECK"),
    ("2024. 10. 17.", "auto", None, min(PAST), None),
])
def test_acquisition_fallback_and_date_order(
    tmp_path, controller, engine, vision, monkeypatch, local_day, local_status, ai_day, expected_day, warning,
):
    scan = write_scan(tmp_path / "dates.png")
    local = {key: (getattr(DEVICE, key), "auto") for key in KEYS if key != "serial_no"}
    local.update(approval_date=("2020. 7. 27.", "auto"), acquisition_date=(local_day, local_status))
    monkeypatch.setattr(engine, "read_crops", Mock(side_effect=[{"serial_no": (DEVICE.serial_no, "auto")}, local]))
    if ai_day is not None:
        vision.fields_by_tag["acquisition_date_p0"] = (ai_day, True)
    read_field = Mock(wraps=vision.read_field_crop)
    monkeypatch.setattr(vision, "read_field_crop", read_field)

    result, = controller.ingest_pdf(scan)
    assert result.record.approval_date == "2020-07-27"
    assert result.record.acquisition_date == expected_day
    assert result.field_statuses["acquisition_date"] == ("needs_check" if warning == "FIELD_NEEDS_CHECK" else "auto")
    assert result.past_dates == tuple(PAST)
    assert result.warnings == ((warning,) if warning else ())
    assert result.status == ("needs_check" if warning else "registered_new")
    assert controller.search_devices(DEVICE.serial_no) == ([] if warning else [result.record])
    if ai_day is None:
        read_field.assert_not_called()
    else:
        bundle, = doc_cropper.crop_document(scan)
        png = next(c.png_bytes for c in bundle.local_crops if c.field_key == "acquisition_date")
        assert result.field_crops["acquisition_date"] == png
        read_field.assert_called_once_with(
            SafeImage("acquisition_date_p0", png, hashlib.sha256(png).hexdigest()), "acquisition_date",
        )


@pytest.mark.parametrize(("current", "remote", "newer"), [
    ("2026.10", "2026.09", False),
    ("2026.10", "2026.10", False),
    ("2026.10", "2027.01", True),
    ("제2026-10호", "제2026-9호", False),
    ("제2026-10호", "제2026-010호", False),
    ("제2026-9호", "제2026-10호", True),
])
def test_notice_versions_compare_numerically(controller, repo, fetcher, monkeypatch, current, remote, newer):
    monkeypatch.setattr(repo, "get_catalog_version", lambda: current)
    fetcher.return_value = f"공고 {remote}"
    message = controller.check_catalog_notice()
    if newer:
        assert remote in message
    else:
        assert message is None


def test_dt03_controller_delegates(tmp_path, controller, registered_scan, monkeypatch):
    candidate, = controller.match_approval_catalog(DEVICE.approval_no, DEVICE.approval_date, DEVICE.model_code)
    assert candidate.model_code == "BAM-1020∑"
    assert controller.match_approval_catalog(DEVICE.approval_no, DEVICE.approval_date,
                                             DEVICE.model_code, DEVICE.maker) == [candidate]
    controller.update_serial(DEVICE.serial_no, "SN-RENAMED")
    assert controller.prepare_session(DEVICE.serial_no)[0] is None
    record, spec = controller.prepare_session("SN-RENAMED")
    assert record.serial_no == "SN-RENAMED" and spec in controller.list_model_specs()

    builtin = Path(doc_cropper.__file__).with_name("presets") / "doc_ktl_record.json"
    preset = json.loads(builtin.read_text(encoding="utf-8"))
    original_ids = controller.list_presets()
    preset["preset_id"] = "custom-editor"
    saved = controller.save_preset(preset, tmp_path)
    assert saved == tmp_path / "custom-editor.json"
    assert controller.list_presets(tmp_path) == [*original_ids, "custom-editor"]
    detect = Mock(wraps=doc_cropper.detect_cells_for_editor)
    monkeypatch.setattr(doc_cropper, "detect_cells_for_editor", detect)
    options = dict(page_index=0, preset_path=saved, h_bar_ratio=.6, v_bar_ratio=.7)
    cells = controller.detect_cells_for_editor(registered_scan, **options)
    assert cells["top"] and cells["bottom"]
    detect.assert_called_once_with(registered_scan, **options)
    controller.delete_preset("custom-editor", tmp_path)
    assert not saved.exists() and controller.list_presets(tmp_path) == original_ids


def test_batch_exports_one_csv_before_recording_each_registered_device(tmp_path, controller, repo, monkeypatch):
    second = replace(DEVICE, serial_no="SN-SECOND")
    for device in (DEVICE, second):
        controller.confirm_device(device, PAST)
    batch = MaskedBatch(DAY, "20261020093000", (), {"first.jpg": "a" * 64})
    other = replace(batch, photo_first="20261020101000", sha256_by_name={"other.jpg": "b" * 64})
    edit = ValueEdit(0, "0.870", "0.871", "2026-10-20T09:45:00")
    sessions = [
        (DEVICE.serial_no, DAY, batch, [PhotoValue(0, edit.new_value, "x1000", "edited")], "2025-09-01", [edit]),
        (second.serial_no, "2026. 10. 21.", other, [("1.10", "number")], None, ()),
        ("UNKNOWN", DAY, other, [("2", "number")], "", ()),
    ]
    target = tmp_path / "batch.csv"
    export = Mock(wraps=controller._exporter.export)
    monkeypatch.setattr(controller._exporter, "export", export)
    record_exam = repo.record_exam

    def record_after_export(*args, **kwargs):
        assert target.is_file()
        if args[0] == second.serial_no:
            assert "edits" not in kwargs
        record_exam(*args, **kwargs)

    monkeypatch.setattr(repo, "record_exam", record_after_export)
    assert controller.finalize_batch_and_export(sessions, target, encoding="cp949") == target
    export.assert_called_once()
    with target.open(encoding="cp949", newline="") as stream:
        assert list(csv.reader(stream)) == [
            [batch.photo_first, "2025-09-01", DEVICE.approval_no, DEVICE.maker, DEVICE.serial_no, "871"],
            [other.photo_first, max(PAST), second.approval_no, second.maker, second.serial_no, "1.10"],
            [other.photo_first, "", "", "", "UNKNOWN", "2"],
        ]
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        logs = db.execute("""
            SELECT serial_no, exam_date, photo_first, values_json, sha256_json, edits_json
            FROM exam_logs JOIN devices ON devices.id = exam_logs.device_id ORDER BY exam_logs.id
        """).fetchall()
    assert [(sn, day, first, json.loads(values), json.loads(hashes), json.loads(edits))
            for sn, day, first, values, hashes, edits in logs] == [
        (DEVICE.serial_no, DAY, batch.photo_first, ["871"], batch.sha256_by_name, [asdict(edit)]),
        (second.serial_no, "2026-10-21", other.photo_first, ["1.10"], other.sha256_by_name, []),
    ]


def test_single_session_override_and_edit(tmp_path, controller):
    controller.confirm_device(DEVICE, PAST)
    batch = MaskedBatch(DAY, "20261020093000", (), {})
    edit = ValueEdit(0, "1", "2", "2026-10-20T09:45:00")
    target = controller.finalize_and_export(
        DEVICE.serial_no, DAY, batch, [("2", "number")], tmp_path / "single.txt",
        fmt="txt", prev_exam_override="", edits=(edit,),
    )
    assert target.read_text(encoding="utf-8-sig").splitlines()[0].split("\t")[1] == ""
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        log, = db.execute("SELECT edits_json FROM exam_logs").fetchone()
    assert json.loads(log) == [asdict(edit)]


@pytest.mark.parametrize("failure", ["date", "confirmation", "conversion", "export"])
def test_failed_batch_preserves_file_and_all_history(tmp_path, controller, failure, monkeypatch):
    controller.confirm_device(DEVICE, PAST)
    batch = MaskedBatch(DAY, "20261020093000", (), {})
    values = {"confirmation": [PhotoValue(0, "", "number", "needs_check")], "conversion": [("abc", "number")]}
    sessions = [
        (DEVICE.serial_no, DAY, batch, [("1", "number")], None, ()),
        ("SECOND", "2026-02-30" if failure == "date" else DAY, batch,
         values.get(failure, [("2", "number")]), None, ()),
    ]
    target = tmp_path / "previous.csv"
    target.write_bytes(b"previous export")
    export = Mock(wraps=controller._exporter.export)
    monkeypatch.setattr(controller._exporter, "export", export)
    if failure == "export":
        export.side_effect = OSError("write failed")
    with pytest.raises(OSError if failure == "export" else B3Error):
        controller.finalize_batch_and_export(sessions, target)
    assert export.call_count == int(failure == "export")
    assert target.read_bytes() == b"previous export"
    assert exam_logs(tmp_path) == []


@pytest.fixture
def photo_export_case(tmp_path, make_photo, repo):
    controller = ExamController(cropper=doc_cropper, ocr=Mock(), repo=repo, masker=photo_masker,
                                vision=Mock(), exporter=CsvTxtExporter())
    batch = photo_masker.mask_photos([make_photo("20261020_100000.jpg"), make_photo("20261020_090000.jpg")])
    values = [PhotoValue(i, raw, "number", "confirmed") for i, raw in enumerate(("10", "20"))]
    sessions = []
    for serial in (DEVICE.serial_no, "SN-SECOND"):
        controller.confirm_device(replace(DEVICE, serial_no=serial), PAST)
        sessions.append((serial, DAY, batch, values, None, ()))
    return controller, sessions, tmp_path / "photos.csv"


@pytest.mark.parametrize("indices", [(0,), (0, 1, 2), (0, 0), (0, 2), (-1, 1)])
def test_photo_export_requires_one_value_per_screen(photo_export_case, tmp_path, indices):
    controller, sessions, target = photo_export_case
    serial, day, batch, values, _, _ = sessions[0]
    invalid = [replace(values[0], photo_index=index) for index in indices]
    with pytest.raises(ControllerError):
        controller.finalize_and_export(serial, day, batch, invalid, target)
    assert not target.exists() and exam_logs(tmp_path) == []


def test_photo_export_orders_csv_and_history_by_photo_index(photo_export_case, tmp_path):
    controller, sessions, target = photo_export_case
    serial, day, batch, values, _, _ = sessions[0]
    controller.finalize_and_export(serial, day, batch, values[::-1], target)
    with target.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.reader(stream)
    assert row[-2:] == json.loads(exam_logs(tmp_path)[0][2]) == ["10", "20"]


@pytest.mark.parametrize("retry_key", [None, "rollback-test"])
def test_second_device_failure_rolls_back_photo_batch(photo_export_case, tmp_path, repo, retry_key):
    controller, sessions, target = photo_export_case
    target.write_bytes(b"previous export")
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        db.execute("""CREATE TRIGGER fail_second BEFORE INSERT ON exam_logs
                      WHEN NEW.device_id = (SELECT id FROM devices WHERE serial_no='SN-SECOND')
                      BEGIN SELECT RAISE(ABORT, 'second device failed'); END""")
        options = {} if retry_key is None else {"retry_key": retry_key}
        with pytest.raises(B3Error, match="second device failed"):
            controller.finalize_batch_and_export(sessions, target, **options)
        assert exam_logs(tmp_path) == []
        assert all(repo.get_by_serial(s[0]).last_exam_date == max(PAST) for s in sessions)
        assert target.read_bytes() == b"previous export"
        db.execute("DROP TRIGGER fail_second")
    controller.finalize_batch_and_export(sessions, target, **options)
    assert len(exam_logs(tmp_path)) == 2


def test_photo_batch_retry_reopens_frozen_export(photo_export_case, tmp_path, monkeypatch):
    controller, sessions, target = photo_export_case
    with monkeypatch.context() as patch:
        patch.setattr(controller._exporter, "export", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            controller.finalize_batch_and_export(sessions, target, retry_key="inspection-1")
    history = exam_logs(tmp_path)
    assert len(history) == 2 and not target.exists()
    with SQLiteDeviceRepository(tmp_path / DB_NAME) as reopened:
        resumed = ExamController(cropper=doc_cropper, ocr=Mock(), repo=reopened, masker=photo_masker,
                                 vision=Mock(), exporter=CsvTxtExporter())
        for _ in range(2):
            resumed.finalize_batch_and_export(sessions, target, retry_key="inspection-1")
            with target.open(encoding="utf-8-sig", newline="") as stream:
                assert [(r[1], r[4]) for r in csv.reader(stream)] == [(max(PAST), s[0]) for s in sessions]
            assert exam_logs(tmp_path) == history
        with pytest.raises(B3Error):
            resumed.finalize_batch_and_export(sessions[::-1], target, retry_key="inspection-1")
        assert exam_logs(tmp_path) == history
