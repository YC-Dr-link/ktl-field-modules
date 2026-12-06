import math
import re
import struct
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, TypeVar, runtime_checkable

from b3_cropper.contracts import (
    B3Error,
    DEFAULT_GENERIC_SPEC,
    ModelSpec,
    PhotoValue,
    SafeImage,
    ValueStatus,
)

from .harness import HarnessPolicy, VisionTrace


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
_KOREAN_DATE = re.compile(r"([0-9]{4})\s*년\s*([0-9]{1,2})\s*월\s*([0-9]{1,2})\s*일")


def _read_text(response: object, *, date: bool) -> tuple[str, ValueStatus]:
    if not isinstance(response, dict):
        raise ValueError("Expected text response.")
    raw = response.get("raw_text")
    if not isinstance(raw, str):
        raise ValueError("Expected raw_text string.")
    if not isinstance(response.get("is_clear"), bool):
        raise ValueError("Expected is_clear boolean.")
    if not response["is_clear"] or not raw.strip():
        return raw, "needs_check"
    if not date:
        return raw, "auto"
    text = raw.strip()
    korean = _KOREAN_DATE.fullmatch(text)
    if korean:
        year, month, day = map(int, korean.groups())
    else:
        trailing_dot = text.endswith(".")
        match = _DATE.fullmatch(text[:-1].rstrip() if trailing_dot else text)
        if not match or (trailing_dot and match[2] != "."):
            return raw, "needs_check"
        year, month, day = map(int, match.group(1, 3, 4))
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    if year >= 1 and 1 <= month <= 12 and 1 <= day <= days[month - 1]:
        return f"{year:04d}-{month:02d}-{day:02d}", "auto"
    return raw, "needs_check"


_UNIT_SYMBOLS = str.maketrans({"μ": "u", "µ": "u", "㎥": "m3", "℃": "c", "ℓ": "l"})


def _norm_unit(text: str) -> str:
    return text.strip().casefold().translate(_UNIT_SYMBOLS)


def _screen_value(index: int, response: object, spec: ModelSpec) -> PhotoValue:
    if not isinstance(response, dict):
        raise ValueError("Invalid screen response.")
    raw = response.get("raw_value")
    clear = response.get("is_clear")
    reason = response.get("reason", "")
    label = response.get("observed_label", "")
    unit = response.get("observed_unit", "")
    multiple = response.get("has_multiple_candidates", False)
    if not (isinstance(raw, str) and isinstance(clear, bool) and isinstance(reason, str)
            and isinstance(label, str) and isinstance(unit, str) and isinstance(multiple, bool)):
        raise ValueError("Invalid screen response.")
    raw, label, unit = raw.strip(), label.strip(), unit.strip()
    screen_type = response.get("screen_type", "")
    if not isinstance(screen_type, str):
        raise ValueError("Invalid screen_type.")
    if spec.has_enum_rules:
        rule = next((r for r in spec.screen_rules if r.screen_type == screen_type), None)
        if rule is None:
            return PhotoValue(index, raw, spec.screen_rules[0].convert, "needs_check",
                              reason or "UNKNOWN_SCREEN_TYPE", "unknown", label, unit)
        matched_type = rule.screen_type
    else:
        rule = (spec.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules)[0]
        matched_type = screen_type.strip() or rule.screen_type
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    status: ValueStatus = "auto"
    if not clear or not math.isfinite(value):
        status, reason = "needs_check", reason or "UNCLEAR_OR_NON_NUMERIC"
    elif not spec.has_enum_rules and multiple:
        status, reason = "needs_check", reason or "MULTIPLE_CANDIDATES"
    elif rule.valid_range is not None and not rule.valid_range[0] <= value <= rule.valid_range[1]:
        status, reason = "needs_check", "OUT_OF_RANGE"
    elif rule.expected_unit.strip() and unit and _norm_unit(rule.expected_unit) != _norm_unit(unit):
        status, reason = "needs_check", "UNIT_MISMATCH"
    return PhotoValue(index, raw, rule.convert, status, reason, matched_type, label, unit)


_T = TypeVar("_T")


class _ReadCall:
    """Attempt count and timing belong to one image, including all retries."""

    def __init__(self, image: SafeImage, policy: HarnessPolicy,
                 sleep: Callable[[float], None]) -> None:
        self.image = image
        self.policy = policy
        self.sleep = sleep
        self.start = time.perf_counter()
        self.attempts = 0

    def read(self, request: Callable[[str], object], parse: Callable[[object], _T]) -> _T:
        hint = ""
        while True:
            self.attempts += 1
            try:
                response = request(hint)
            except (TimeoutError, ConnectionError):
                if self.attempts > self.policy.max_retries:
                    raise
            else:
                try:
                    return parse(response)
                except (KeyError, TypeError, ValueError) as exc:
                    if not self.policy.retry_on_schema_error or self.attempts > self.policy.max_retries:
                        raise
                    hint = (f"\n[SCHEMA_REPAIR_HINT] {type(exc).__name__}: {exc}. "
                            "Return valid JSON matching the required schema keys and types.")
            if self.policy.backoff_sec:
                self.sleep(self.policy.backoff_sec * 2 ** (self.attempts - 1))

    def trace(self, operation: str, status: ValueStatus, reason: str = "",
              spec: ModelSpec | None = None, matched_type: str = "") -> VisionTrace:
        mode = ""
        if spec is not None:
            mode = "enum_locked" if spec.has_enum_rules else "open_discovery"
        return VisionTrace(operation, self.image.tag, mode, spec.model_code if spec else "",
                           self.attempts, (time.perf_counter() - self.start) * 1000,
                           matched_type, status, reason)


def _parse_dates(response: object) -> list[tuple[str, ValueStatus]]:
    if not isinstance(response, dict) or not isinstance(response.get("dates"), list):
        raise ValueError("Expected dates array.")
    return [_read_text(row, date=True) for row in response["dates"]]


class _VisionReader:
    def __init__(self, policy: HarnessPolicy, sleep_fn: Callable[[float], None]) -> None:
        self.policy = policy
        self._sleep = sleep_fn
        self.last_traces: list[VisionTrace] = []

    def _call(self, image: SafeImage) -> _ReadCall:
        return _ReadCall(image, self.policy, self._sleep)

    def _dates(self, image: SafeImage, hint: str = "") -> object:
        raise NotImplementedError

    def _field(self, image: SafeImage, field_key: str, hint: str = "") -> object:
        raise NotImplementedError

    def _screen(self, image: SafeImage, spec: ModelSpec, hint: str = "") -> object:
        raise NotImplementedError

    def read_past_dates(self, date_col: SafeImage) -> list[tuple[str, ValueStatus]]:
        self.last_traces = []
        image = validate_safe_image(date_col)
        call = self._call(image)
        try:
            rows = call.read(lambda hint: self._dates(image, hint), _parse_dates)
            status: ValueStatus = "needs_check" if any(s == "needs_check" for _, s in rows) else "auto"
            trace = call.trace("read_past_dates", status)
        except Exception as exc:
            rows = [("", "failed")]
            trace = call.trace("read_past_dates", "failed", type(exc).__name__)
        self.last_traces = [trace]
        return rows

    def read_field_crop(self, crop: SafeImage, field_key: str) -> tuple[str, ValueStatus]:
        self.last_traces = []
        image = validate_safe_image(crop)
        call = self._call(image)
        reason = ""
        try:
            result = call.read(lambda hint: self._field(image, field_key, hint),
                               lambda row: _read_text(row, date=field_key.endswith("_date")))
        except Exception as exc:
            result = ("", "failed")
            reason = type(exc).__name__
        self.last_traces = [call.trace("read_field_crop", result[1], reason)]
        return result

    def read_screens(self, screens: tuple[SafeImage, ...], spec: ModelSpec) -> list[PhotoValue]:
        self.last_traces = []
        images = tuple(validate_safe_image(image) for image in screens)
        rules = spec.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules

        def read_one(index: int) -> tuple[PhotoValue, VisionTrace]:
            image = images[index]
            call = self._call(image)
            try:
                result = call.read(lambda hint: self._screen(image, spec, hint),
                                   lambda row: _screen_value(index, row, spec))
            except Exception as exc:
                result = PhotoValue(index, "", rules[0].convert, "failed", type(exc).__name__)
            return result, call.trace("read_screens", result.status, result.reason,
                                      spec, result.matched_screen_type)

        indices = range(len(images))
        if self.policy.max_workers > 1 and len(images) > 1:
            with ThreadPoolExecutor(max_workers=self.policy.max_workers) as readers:
                pairs = list(readers.map(read_one, indices))
        else:
            pairs = [read_one(i) for i in indices]
        self.last_traces = [trace for _, trace in pairs]
        return [value for value, _ in pairs]


class FakeVisionAI(_VisionReader):
    def __init__(
        self,
        *,
        past_dates_by_tag: dict[str, list[tuple[str, bool]] | Exception] | None = None,
        fields_by_tag: dict[str, tuple[str, bool] | Exception] | None = None,
        screens_by_tag: dict[str, dict[str, object] | Exception] | None = None,
        default_screen_value: str = "1.000",
    ) -> None:
        super().__init__(HarnessPolicy(max_retries=0), time.sleep)
        self.past_dates_by_tag = past_dates_by_tag or {}
        self.fields_by_tag = fields_by_tag or {}
        self.screens_by_tag = screens_by_tag or {}
        self.default_screen_value = default_screen_value
        self.calls: list[tuple[str, str, str]] = []

    def _dates(self, image: SafeImage, hint: str = "") -> dict[str, object]:
        self.calls.append(("read_past_dates", image.tag, ""))
        rows = self.past_dates_by_tag.get(image.tag, [])
        if isinstance(rows, Exception):
            raise rows
        return {"dates": [{"raw_text": raw, "is_clear": clear} for raw, clear in rows]}

    def _field(self, image: SafeImage, field_key: str, hint: str = "") -> dict[str, object]:
        self.calls.append(("read_field_crop", image.tag, field_key))
        field = self.fields_by_tag.get(image.tag, ("", False))
        if isinstance(field, Exception):
            raise field
        return {"raw_text": field[0], "is_clear": field[1]}

    def _screen(self, image: SafeImage, spec: ModelSpec, hint: str = "") -> dict[str, object]:
        self.calls.append(("read_screens", image.tag, spec.model_code))
        response = self.screens_by_tag.get(image.tag)
        if isinstance(response, Exception):
            raise response
        if response is None:
            default_type = spec.screen_rules[0].screen_type if spec.screen_rules else "generic_main"
            return {"screen_type": default_type, "raw_value": self.default_screen_value, "is_clear": True}
        return response


TransportFn = Callable[[str, bytes, dict[str, object]], dict[str, object]]


def _schema(properties: dict[str, object]) -> dict[str, object]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _text_schema() -> dict[str, object]:
    return _schema({"raw_text": {"type": "string"}, "is_clear": {"type": "boolean"}})


class AdapterVisionAI(_VisionReader):
    def __init__(self, transport: TransportFn, *, policy: HarnessPolicy | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep) -> None:
        super().__init__(policy or HarnessPolicy(), sleep_fn)
        self.transport = transport

    def _send(self, prompt: str, image: SafeImage, schema: dict[str, object]) -> dict[str, object]:
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(self.transport, prompt, image.clean_png_bytes, schema)
            return future.result(timeout=self.policy.timeout_sec)
        finally:
            # A timed-out transport may still be running. Other images have independent deadlines.
            executor.shutdown(wait=False, cancel_futures=True)

    def build_screen_prompt(self, spec: ModelSpec) -> tuple[str, dict[str, object]]:
        rules = spec.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules
        properties: dict[str, object] = {
            "screen_type": {"type": "string"},
            "raw_value": {"type": "string"},
            "is_clear": {"type": "boolean"},
            "reason": {"type": "string"},
            "observed_label": {"type": "string"},
            "observed_unit": {"type": "string"},
        }
        if spec.has_enum_rules:
            targets = "\n".join(f"- {r.screen_type}: {r.target_label}"
                                + (f" (단위: {r.expected_unit})" if r.expected_unit else "")
                                for r in rules)
            prompt = (f"화면 종류별 판독 대상은 다음과 같다.\n{targets}\n"
                      '등록된 화면 종류 중 어디에도 해당하지 않으면 screen_type을 반드시 "unknown"으로 답하라.')
            names = dict.fromkeys(name for name in spec.allowed_screen_types if name != "unknown")
            properties["screen_type"] = {"type": "string", "enum": [*names, "unknown"]}
        else:
            prompt = (f"전용 화면 규칙(Enum)이 미등록된 기기 화면이다. 대상 힌트: {rules[0].target_label} "
                      f"(분류: {spec.category}). 관찰한 화면 종류를 screen_type에 적어라. "
                      "주 측정값 후보 숫자가 여러 개라 특정하기 모호하면 has_multiple_candidates를 true로 표시하라.")
            properties["has_multiple_candidates"] = {"type": "boolean"}
        prompt += ("\n대상 라벨 옆 주 측정값 하나만 읽어라. 6자리 카운트와 날짜·시각은 제외한다. "
                   "부호와 소수점을 그대로 보존하고 환산하지 않는다. 화면에서 실제로 읽은 라벨(observed_label)과 "
                   "단위(observed_unit)를 함께 기록하라. 불분명하면 is_clear를 false로 표시하고 reason에 사유를 적어라.")
        return prompt, _schema(properties)

    def _dates(self, image: SafeImage, hint: str = "") -> dict[str, object]:
        schema = _schema({"dates": {"type": "array", "items": _text_schema()}})
        return self._send("날짜를 위에서 아래로 순서대로 읽어라." + hint, image, schema)

    def _field(self, image: SafeImage, field_key: str, hint: str = "") -> dict[str, object]:
        return self._send(f"{field_key} 칸의 글자를 읽어라." + hint, image, _text_schema())

    def _screen(self, image: SafeImage, spec: ModelSpec, hint: str = "") -> dict[str, object]:
        prompt, schema = self.build_screen_prompt(spec)
        return self._send(prompt + hint, image, schema)
