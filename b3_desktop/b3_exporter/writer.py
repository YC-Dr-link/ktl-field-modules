import csv
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    InvalidOperation,
    localcontext,
)
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from b3_cropper.contracts import B3Error, ConvertMode, ExportRow


class ExportError(B3Error):
    """Value formatting or CSV/TXT file export error."""


def format_value(raw_value: str, convert: ConvertMode) -> str:
    if not isinstance(raw_value, str) or not (value := raw_value.strip()):
        raise ExportError("INVALID_VALUE", "A nonempty numeric string is required.")
    if len(value) > 128:
        raise ExportError("INVALID_NUMBER", "Numeric text must be at most 128 characters.")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ExportError("INVALID_VALUE", "Invalid decimal value.") from exc
    if not number.is_finite():
        raise ExportError("INVALID_VALUE", "A finite decimal value is required.")
    if abs(number.adjusted()) > 1000:
        raise ExportError("INVALID_NUMBER", "Decimal magnitude is outside the supported range.")

    if convert == "number":
        if "e" in value.lower():
            return format(number, "f")
        return value.removeprefix("+")
    if convert != "x1000":
        raise ExportError("INVALID_VALUE", "Unsupported conversion mode.")
    if number.is_zero():
        return "0"

    # Keep the entire product, including space for a carry when rounding.
    precision = max(len(number.as_tuple().digits) + 3, number.adjusted() + 5)
    with localcontext(Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX)):
        scaled = (number * Decimal(1000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return "0" if scaled.is_zero() else str(scaled)


def _row_fields(row: ExportRow) -> tuple[str, ...]:
    for value in row.formatted_values:
        if not isinstance(value, str) or not value.strip() or "\r" in value or "\n" in value:
            raise ExportError("INVALID_VALUE", "Expected a nonempty, single-line reading.")

    record = row.record
    prev_exam = row.prev_exam_override
    if prev_exam is None:
        prev_exam = (record.last_exam_date or "") if record is not None else ""
    if record is None:
        return (row.photo_first, prev_exam, "", "", row.serial_no, *row.formatted_values)
    return (
        row.photo_first,
        prev_exam,
        record.approval_no,
        record.maker,
        row.serial_no or record.serial_no,
        *row.formatted_values,
    )


class CsvTxtExporter:
    def format_value(self, raw_value: str, convert: ConvertMode) -> str:
        return format_value(raw_value, convert)

    def export(
        self,
        rows: list[ExportRow],
        out_path: str | Path,
        *,
        fmt: Literal["csv", "txt"] = "csv",
        encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig",
    ) -> Path:
        if not rows:
            raise ExportError("EMPTY_EXPORT", "At least one row is required.")
        if fmt not in ("csv", "txt"):
            raise ExportError("UNSUPPORTED_FORMAT", "Unsupported output format.")
        if encoding not in ("utf-8-sig", "cp949"):
            raise ExportError("UNSUPPORTED_ENCODING", "Unsupported output encoding.")

        temporary = None
        try:
            target = Path(out_path)
            if "\x00" in str(target):
                raise ExportError("EXPORT_IO_ERROR", "Invalid output path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding=encoding, newline="", dir=target.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                if fmt == "csv":
                    writer = csv.writer(stream, lineterminator="\n")
                    for row in rows:
                        fields = _row_fields(row)
                        # An LF terminator alone does not make csv.writer quote a CR.
                        if any("\r" in field for field in fields):
                            csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_ALL).writerow(fields)
                        else:
                            writer.writerow(fields)
                else:
                    for row in rows:
                        fields = _row_fields(row)
                        if any("\t" in field or "\r" in field or "\n" in field for field in fields):
                            raise ExportError("INVALID_VALUE", "Tab or newline in a TXT field.")
                        stream.write("\t".join(fields) + "\n")
            temporary.replace(target)
            temporary = None
        except (OSError, UnicodeEncodeError) as exc:
            raise ExportError("WRITE_FAILED", "Could not write the export file.") from exc
        except ValueError as exc:
            raise ExportError("EXPORT_IO_ERROR", "Invalid output path") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return target
