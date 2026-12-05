import ast
import csv
from decimal import localcontext
from pathlib import Path

import pytest

from b3_cropper.contracts import B3Error, DeviceRecord
from b3_exporter import CsvTxtExporter, ExportError, ExportRow, format_value


def test_ast_contract_isolation_and_stdlib_only():
    package = Path(__file__).resolve().parents[1] / "b3_exporter"
    stdlib = {"csv", "decimal", "io", "pathlib", "tempfile", "typing"}
    contract = {"B3Error", "ConvertMode", "DeviceRecord", "ExportRow"}
    for source in package.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(name.name in stdlib for name in node.names), source
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module == "writer", source
                elif node.module == "b3_cropper.contracts":
                    assert all(name.name in contract for name in node.names), source
                else:
                    assert node.module in stdlib, source


def test_format_value_decimal_half_up_and_precision_preservation():
    exporter = CsvTxtExporter()
    for raw, expected in [
        ("+1.0306", "1.0306"), ("1.0300", "1.0300"), ("-0.012", "-0.012"),
        (" -0.0120 ", "-0.0120"), ("1e-3", "0.001"), ("-0.0", "-0.0"),
        ("+0.869", "0.869"),
    ]:
        assert format_value(raw, "number") == expected
    with localcontext() as context:
        context.prec = 3
        for raw, expected in [
            ("0.869", "869"), ("0.8685", "869"), ("-0.0004", "0"),
            ("-0.0015", "-2"), ("0.86849999999999999999999999999999", "868"),
            ("1e30", "1" + "0" * 33),
        ]:
            assert exporter.format_value(raw, "x1000") == expected
    for raw, mode in [
        ("", "number"), ("  ", "x1000"), (None, "number"), (5, "x1000"),
        ("측정중", "number"), ("---", "x1000"), ("NaN", "number"),
        ("Inf", "x1000"), ("-Infinity", "number"), ("1", "unknown"),
    ]:
        with pytest.raises(ExportError) as error:
            format_value(raw, mode)
        assert isinstance(error.value, B3Error)
        assert error.value.code == "INVALID_VALUE"


def _record():
    return DeviceRecord(
        serial_no="가상기기", model_code="모형", device_name="연습용",
        maker='가상제조사, "예시"', approval_no="가상승인",
        approval_date="승인일", acquisition_date="취득일",
        first_exam_date="최초검사일", last_exam_date="직전검사일",
    )


def test_csv_and_txt_export_registered_and_unregistered_rows(tmp_path):
    record = _record()
    rows = [
        ExportRow("첫사진", "", record, ("1", "2", "3", "4", "5", "6")),
        ExportRow("다음사진", "미등록", None, ("1.00", "2.30", "0")),
        ExportRow("다른사진", "행기기", record, ()),
    ]
    expected = [
        ["첫사진", "직전검사일", "가상승인", '가상제조사, "예시"', "가상기기",
         "1", "2", "3", "4", "5", "6"],
        ["다음사진", "", "", "", "미등록", "1.00", "2.30", "0"],
        ["다른사진", "직전검사일", "가상승인", '가상제조사, "예시"', "행기기"],
    ]
    exporter = CsvTxtExporter()
    for fmt in ("csv", "txt"):
        target = tmp_path / "nested" / f"data.{fmt}"
        assert exporter.export(rows, str(target), fmt=fmt) == target
        with target.open(encoding="utf-8-sig", newline="") as stream:
            if fmt == "csv":
                assert list(csv.reader(stream)) == expected
            else:
                assert stream.read() == "".join("\t".join(fields) + "\n" for fields in expected)


@pytest.mark.parametrize("fmt", ["csv", "txt"])
def test_external_exam_override_in_second_column(tmp_path, fmt):
    rows = [
        ExportRow("사진", "기기", record, (), prev_exam_override=override)
        for record in (_record(), None)
        for override in ("26-123456-01", "")
    ]
    target = tmp_path / f"data.{fmt}"
    CsvTxtExporter().export(rows, target, fmt=fmt)
    with target.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="," if fmt == "csv" else "\t")
        assert [fields[1] for fields in reader] == ["26-123456-01", "", "26-123456-01", ""]


@pytest.mark.parametrize("separator", ["\t", "\r", "\n"])
def test_prev_exam_override_delimiters(tmp_path, separator):
    override = f"26-123456-01{separator}추가"
    row = ExportRow("사진", "기기", None, (), prev_exam_override=override)
    exporter = CsvTxtExporter()
    with pytest.raises(ExportError) as error:
        exporter.export([row], tmp_path / "data.txt", fmt="txt")
    assert error.value.code == "INVALID_VALUE"

    target = tmp_path / "data.csv"
    exporter.export([row], target, fmt="csv")
    with target.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [["사진", override, "", "", "기기"]]


def test_encodings_utf8_sig_cp949_and_atomic_error_cleanup(tmp_path):
    exporter = CsvTxtExporter()
    row = ExportRow("사진", "모형", None, ("1.00",))
    text = "사진,,,,모형,1.00\n"
    target = tmp_path / "data.csv"
    exporter.export([row], target)
    raw = target.read_bytes()
    assert raw[:3] == b"\xef\xbb\xbf"
    assert raw[3:].decode("utf-8") == text

    exporter.export([row], target, encoding="cp949")
    original = target.read_bytes()
    assert original.decode("cp949") == text
    invalid = ExportRow("\U0001f642", "", None, ("2",))
    for rows, code in [([row, invalid], "WRITE_FAILED"), ([], "EMPTY_EXPORT")]:
        with pytest.raises(ExportError) as error:
            exporter.export(rows, target, encoding="cp949")
        assert error.value.code == code
        assert target.read_bytes() == original
        assert list(tmp_path.iterdir()) == [target]


def test_field_validation_and_unsupported_options(tmp_path):
    target = tmp_path / "existing"
    target.write_bytes(b"original")
    exporter = CsvTxtExporter()
    good = ExportRow("사진", "", None, ("1",))
    for fmt in ("csv", "txt"):
        for value in ("", " ", "1\n", "\r2"):
            bad = ExportRow("사진", "", None, (value,))
            with pytest.raises(ExportError) as error:
                exporter.export([good, bad], target, fmt=fmt)
            assert error.value.code == "INVALID_VALUE"
    for bad in [
        ExportRow("가\t나", "", None, ()), ExportRow("가\n나", "", None, ()),
        ExportRow("", "가\r나", None, ()), ExportRow("", "", None, ("1\t2",)),
    ]:
        with pytest.raises(ExportError) as error:
            exporter.export([good, bad], target, fmt="txt")
        assert error.value.code == "INVALID_VALUE"
    for options, code in [
        ({"fmt": "other"}, "UNSUPPORTED_FORMAT"),
        ({"encoding": "ascii"}, "UNSUPPORTED_ENCODING"),
    ]:
        with pytest.raises(ExportError) as error:
            exporter.export([good], target, **options)
        assert error.value.code == code
    assert target.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


def test_csv_metadata_line_breaks_and_replace_failure(tmp_path):
    exporter = CsvTxtExporter()
    row = ExportRow("가\r나\n다", "", None, ("1",))
    target = tmp_path / "data.csv"
    exporter.export([row], target)
    with target.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [["가\r나\n다", "", "", "", "", "1"]]

    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(ExportError) as error:
        exporter.export([row], directory)
    assert error.value.code == "WRITE_FAILED"
    assert directory.is_dir()
    assert set(tmp_path.iterdir()) == {target, directory}
