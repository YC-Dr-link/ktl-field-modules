import math
import re
import struct
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from b3_cropper.contracts import (
    B3Error,
    DEFAULT_GENERIC_SPEC,
    ModelSpec,
    PhotoValue,
    SafeImage,
    ScreenRule,
    ValueStatus,
)


class VisionError(B3Error):
    """Vision AI input safety or protocol configuration error."""


def _unsafe(message: str) -> VisionError:
    return VisionError("UNSAFE_IMAGE_INPUT", message)


def _check_text_chunk(kind: bytes, payload: bytes) -> None:
    if b"exif" in payload.lower():
        raise _unsafe("EXIF text in PNG.")
    # Compressed text cannot be inspected with the permitted byte parser.
    if kind == b"zTXt":
        raise _unsafe("Uninspectable compressed PNG text.")
    if kind == b"iTXt":
        keyword_end = payload.find(b"\0")
        if keyword_end < 1 or payload[keyword_end + 1:keyword_end + 3] != b"\0\0":
            raise _unsafe("Invalid or compressed international PNG text.")


def validate_safe_image(image: object) -> SafeImage:
    if not isinstance(image, SafeImage):
        raise _unsafe("Expected SafeImage.")
    data = image.clean_png_bytes
    if not isinstance(data, bytes) or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise _unsafe("Expected PNG bytes.")

    offset = 8
    has_data = False
    while offset + 12 <= len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        start = offset + 8
        end = start + length
        next_offset = end + 4  # Skip the chunk CRC.
        if next_offset > len(data):
            raise _unsafe("Truncated PNG chunk.")
        if offset == 8 and (kind != b"IHDR" or length != 13):
            raise _unsafe("Missing PNG header.")
        if kind == b"eXIf":
            raise _unsafe("EXIF chunk in PNG.")
        if kind in (b"tEXt", b"zTXt", b"iTXt"):
            _check_text_chunk(kind, data[start:end])
        if kind == b"IDAT":
            has_data = True
        if kind == b"IEND":
            if length or next_offset != len(data) or not has_data:
                raise _unsafe("Invalid PNG end.")
            break
        offset = next_offset
    else:
        raise _unsafe("Missing PNG end.")

    if not isinstance(image.source_sha256, str) or not re.fullmatch(
        r"[0-9A-Fa-f]{64}", image.source_sha256
    ):
        raise _unsafe("Invalid source SHA-256.")
    return image


@runtime_checkable
class VisionAIClient(Protocol):
    def read_past_dates(self, date_col: SafeImage) -> list[tuple[str, ValueStatus]]: ...

    def read_field_crop(self, crop: SafeImage, field_key: str) -> tuple[str, ValueStatus]: ...

    def read_screens(self, screens: tuple[SafeImage, ...], spec: ModelSpec) -> list[PhotoValue]: ...


_DATE = re.compile(r"([0-9]{4})\s*([./-])\s*([0-9]{1,2})\s*\2\s*([0-9]{1,2})")


def _read_text(response: object, *, date: bool) -> tuple[str, ValueStatus]:
    if not isinstance(response, dict):
        raise ValueError("Expected text response.")
    raw = response.get("raw_text")
    if not isinstance(raw, str):
        raise ValueError("Expected raw_text string.")
    if response.get("is_clear") is not True or not raw.strip():
        return raw, "needs_check"
    if not date:
        return raw, "auto"
    match = _DATE.fullmatch(raw.strip())
    if match:
        year, month, day = map(int, match.group(1, 3, 4))
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        if year >= 1 and 1 <= month <= 12 and 1 <= day <= days[month - 1]:
            return f"{year:04d}-{month:02d}-{day:02d}", "auto"
    return raw, "needs_check"


def _screen_value(
    index: int, response: dict[str, object], rules: tuple[ScreenRule, ...]
) -> PhotoValue:
    rule = next((r for r in rules if r.screen_type == response.get("screen_type")), rules[0])
    raw = response["raw_value"]
    reason = response.get("reason", "")
    if not isinstance(raw, str) or not isinstance(reason, str):
        raise ValueError("Invalid screen response.")
    raw = raw.strip()
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    status: ValueStatus = "auto"
    if response.get("is_clear") is not True or not math.isfinite(value):
        status, reason = "needs_check", reason or "UNCLEAR_OR_NON_NUMERIC"
    elif rule.valid_range is not None and not rule.valid_range[0] <= value <= rule.valid_range[1]:
        status, reason = "needs_check", "OUT_OF_RANGE"
    return PhotoValue(index, raw, rule.convert, status, reason)


class _VisionReader:
    def _dates(self, image: SafeImage) -> list[object]:
        raise NotImplementedError

    def _field(self, image: SafeImage, field_key: str) -> dict[str, object]:
        raise NotImplementedError

    def _screen(self, image: SafeImage, spec: ModelSpec) -> dict[str, object]:
        raise NotImplementedError

    def read_past_dates(self, date_col: SafeImage) -> list[tuple[str, ValueStatus]]:
        image = validate_safe_image(date_col)
        try:
            return [_read_text(row, date=True) for row in self._dates(image)]
        except Exception:
            return []

    def read_field_crop(self, crop: SafeImage, field_key: str) -> tuple[str, ValueStatus]:
        image = validate_safe_image(crop)
        try:
            return _read_text(self._field(image, field_key), date=field_key.endswith("_date"))
        except Exception:
            return "", "failed"

    def read_screens(self, screens: tuple[SafeImage, ...], spec: ModelSpec) -> list[PhotoValue]:
        images = tuple(validate_safe_image(image) for image in screens)
        rules = spec.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules
        results = []
        for index, image in enumerate(images):
            try:
                result = _screen_value(index, self._screen(image, spec), rules)
            except Exception as exc:
                result = PhotoValue(index, "", rules[0].convert, "failed", type(exc).__name__)
            results.append(result)
        return results


class FakeVisionAI(_VisionReader):
    def __init__(
        self,
        *,
        past_dates_by_tag: dict[str, list[tuple[str, bool]] | Exception] | None = None,
        fields_by_tag: dict[str, tuple[str, bool] | Exception] | None = None,
        screens_by_tag: dict[str, dict[str, object] | Exception] | None = None,
        default_screen_value: str = "1.000",
    ) -> None:
        self.past_dates_by_tag = past_dates_by_tag or {}
        self.fields_by_tag = fields_by_tag or {}
        self.screens_by_tag = screens_by_tag or {}
        self.default_screen_value = default_screen_value
        self.calls: list[tuple[str, str, str]] = []

    def _dates(self, image: SafeImage) -> list[object]:
        self.calls.append(("read_past_dates", image.tag, ""))
        rows = self.past_dates_by_tag.get(image.tag, [])
        if isinstance(rows, Exception):
            raise rows
        return [{"raw_text": raw, "is_clear": clear} for raw, clear in rows]

    def _field(self, image: SafeImage, field_key: str) -> dict[str, object]:
        self.calls.append(("read_field_crop", image.tag, field_key))
        field = self.fields_by_tag.get(image.tag, ("", False))
        if isinstance(field, Exception):
            raise field
        return {"raw_text": field[0], "is_clear": field[1]}

    def _screen(self, image: SafeImage, spec: ModelSpec) -> dict[str, object]:
        self.calls.append(("read_screens", image.tag, spec.model_code))
        response = self.screens_by_tag.get(image.tag)
        if isinstance(response, Exception):
            raise response
        if response is None:
            return {"screen_type": "", "raw_value": self.default_screen_value, "is_clear": True}
        return response


TransportFn = Callable[[str, bytes, dict[str, object]], dict[str, object]]


def _schema(properties: dict[str, object]) -> dict[str, object]:
    return {"type": "object", "properties": properties, "required": list(properties)}


def _text_schema() -> dict[str, object]:
    return _schema({"raw_text": {"type": "string"}, "is_clear": {"type": "boolean"}})


class AdapterVisionAI(_VisionReader):
    def __init__(self, transport: TransportFn) -> None:
        self.transport = transport

    def build_screen_prompt(self, spec: ModelSpec) -> tuple[str, dict[str, object]]:
        rules = spec.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules
        targets = "\n".join(f"{r.screen_type}: {r.target_label}" for r in rules)
        prompt = (
            f"화면 종류별 판독 대상은 다음과 같다.\n{targets}\n"
            "해당 화면의 대상 라벨 옆 주 측정값 하나만 읽어라. "
            "6자리 카운트와 날짜·시각은 제외한다. 부호와 소수점을 그대로 보존하고 "
            "환산하지 않는다. 불분명하면 is_clear를 false로 표시하고 reason에 사유를 적어라."
        )
        return prompt, _schema({
            "screen_type": {"type": "string"},
            "raw_value": {"type": "string"},
            "is_clear": {"type": "boolean"},
            "reason": {"type": "string"},
        })

    def _dates(self, image: SafeImage) -> list[object]:
        schema = _schema({"dates": {"type": "array", "items": _text_schema()}})
        response = self.transport("날짜를 위에서 아래로 순서대로 읽어라.", image.clean_png_bytes, schema)
        rows = response["dates"]
        if not isinstance(rows, list):
            raise ValueError("Expected dates array.")
        return rows

    def _field(self, image: SafeImage, field_key: str) -> dict[str, object]:
        return self.transport(f"{field_key} 칸의 글자를 읽어라.", image.clean_png_bytes, _text_schema())

    def _screen(self, image: SafeImage, spec: ModelSpec) -> dict[str, object]:
        prompt, schema = self.build_screen_prompt(spec)
        return self.transport(prompt, image.clean_png_bytes, schema)
