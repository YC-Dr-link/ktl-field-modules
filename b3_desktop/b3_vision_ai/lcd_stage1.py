"""Locate LCD screens and extract the registered fields from safe photos."""

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from b3_cropper.contracts import DIRECTION_TO_ROT_CW, SafeImage, Stage1Result, TemplateSpec

from .client import VisionError, _ReadCall, _schema, validate_safe_image
from .harness import HarnessPolicy


@dataclass(frozen=True)
class Stage1Config:
    model: str = "gemini-3.8-flash"
    thinking_level: str = "low"
    temperature: float = 0.0
    max_output_tokens: int = 600

    def __post_init__(self) -> None:
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 256:
            raise ValueError("max_output_tokens must be an integer >= 256.")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative.")


@dataclass(frozen=True)
class Stage1TransportRequest:
    config: Stage1Config
    prompt: str
    png_bytes: bytes
    json_schema: dict[str, object]


Stage1TransportFn = Callable[[Stage1TransportRequest], dict[str, object]]


@runtime_checkable
class Stage1Extractor(Protocol):
    def extract_photos(self, photos: Sequence[SafeImage],
                       templates: Sequence[TemplateSpec] = ()) -> list[Stage1Result]: ...


def box1000_to_ltrb(raw_box: object) -> tuple[float, float, float, float]:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError("Expected four LCD box coordinates.")
    for x in raw_box:
        if type(x) not in (int, float) or not 0 <= x <= 1000 or not math.isfinite(x):
            raise ValueError("Expected finite LCD coordinates in 0..1000.")
    ymin, xmin, ymax, xmax = raw_box
    if ymin >= ymax or xmin >= xmax:
        raise ValueError("Expected a nonempty LCD box in ymin, xmin, ymax, xmax order.")
    return xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0


def _format_coordinate(value: float) -> str:
    fixed = f"{value:.3f}"
    return fixed if float(fixed) == value else str(value)


def _instructions(templates: Sequence[TemplateSpec]) -> tuple[str, dict[str, object]]:
    directions = list(DIRECTION_TO_ROT_CW)
    properties: dict[str, object] = {
        "screen_type": {"type": "string", "minLength": 1},
        "text_top_direction": {"type": "string", "enum": directions},
        "lcd_box_1000": {"type": ["array", "null"], "minItems": 4, "maxItems": 4,
                         "items": {"type": "number", "minimum": 0, "maximum": 1000}},
    }
    prompt = (
        'Identify the digital/LCD instrument screen. Return screen_type "unknown" for '
        'a nameplate, calibration or certificate sticker, exterior housing, or standard film. '
        'Give text_top_direction (top, right, bottom, left) relative to the supplied photo. '
        'Give lcd_box_1000 as [ymin, xmin, ymax, xmax] in 0..1000 on that same photo, '
        'or null if there is no screen.'
    )
    if templates:
        properties["screen_type"] = {"type": "string",
                                     "enum": [*(t.template_key for t in templates), "unknown"]}
        field_props = {f.field_key: {"type": "string"} for t in templates for f in t.fields}
        properties["values"] = _schema(field_props)
        prompt += (
            '\nChoose a registered screen_type below. Return "unknown" for an unrecognized '
            'screen. Return values mapping each matched field_key to its raw string. Preserve '
            'the sign and decimal point without unit conversion. Include every key in values. '
            'Use "" for unmatched fields, and "" for every field on an unknown screen. '
            'Read each field only inside its upright_rel_box. Coordinates are '
            '(left, top, right, bottom) in 0..1 inside the detected LCD panel '
            'after rotating text_top_direction upright.'
        )
        for template in templates:
            prompt += f"\n{template.template_key}:"
            for field in template.fields:
                box = ", ".join(_format_coordinate(value) for value in field.rel_box)
                prompt += f"\n  {field.field_key}: {field.label} upright_rel_box=[{box}]"
    else:
        prompt += "\nGive a concise screen_type identifier for a recognized LCD. Do not read values."
    return prompt, _schema(properties)


def _parse(index: int, response: object, templates: Sequence[TemplateSpec]) -> Stage1Result:
    if not isinstance(response, dict):
        raise ValueError("Expected a screen object.")
    allowed = {"screen_type", "text_top_direction", "lcd_box_1000", "values"}
    if not set(response).issubset(allowed):
        raise ValueError("Unexpected keys in Stage 1 response")
    if "values" in response:
        values = response["values"]
        if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
            raise ValueError("Expected values mapping field keys to strings.")
        known = {f.field_key for t in templates for f in t.fields}
        if not set(values).issubset(known):
            raise ValueError("Unexpected field key in Stage 1 values")
    screen = response["screen_type"]
    direction = response["text_top_direction"]
    if not isinstance(screen, str) or not screen.strip():
        raise ValueError("Expected a nonempty screen_type.")
    if not isinstance(direction, str) or direction not in DIRECTION_TO_ROT_CW:
        raise ValueError("Expected a valid text_top_direction.")
    rotation = DIRECTION_TO_ROT_CW[direction]
    if screen == "unknown":
        box = None
        if response.get("lcd_box_1000") is not None:
            try:
                box = box1000_to_ltrb(response["lcd_box_1000"])
            except ValueError:
                pass  # Non-screen photos have no required geometry.
        return Stage1Result(index, screen, direction, rotation, box, status="unknown")
    box = box1000_to_ltrb(response["lcd_box_1000"])
    if not templates:
        return Stage1Result(index, screen, direction, rotation, box, status="discovery")
    matched = next((t for t in templates if t.template_key == screen), None)
    if matched is None:
        raise ValueError("Expected a registered screen_type or unknown.")
    values = response["values"]
    raw_values = tuple((f.field_key, values.get(f.field_key, "").strip()) for f in matched.fields)
    return Stage1Result(index, screen, direction, rotation, box, raw_values)


def _failed(index: int, exc: Exception) -> Stage1Result:
    return Stage1Result(index, "", status="failed", error_reason=type(exc).__name__)


class AdapterStage1Extractor:
    def __init__(self, transport: Stage1TransportFn, *, config: Stage1Config | None = None,
                 policy: HarnessPolicy | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.transport = transport
        self.config = config or Stage1Config()
        self.policy = policy or HarnessPolicy()
        self._sleep = sleep_fn

    def extract_photos(self, photos: Sequence[SafeImage],
                       templates: Sequence[TemplateSpec] = ()) -> list[Stage1Result]:
        images = tuple(validate_safe_image(photo) for photo in photos)
        templates = tuple(templates)
        if any(t.template_key.strip().casefold() == "unknown" for t in templates):
            raise VisionError("INVALID_TEMPLATE_KEY", "Template key 'unknown' is reserved.")
        if len({t.template_key for t in templates}) != len(templates):
            raise VisionError("INVALID_TEMPLATE_KEY", "Duplicate screen template key.")
        if len(templates) + 1 + len(DIRECTION_TO_ROT_CW) > 1000:
            raise VisionError("INVALID_TEMPLATE_KEY", "Stage 1 schema exceeds 1000 enum entries.")
        for template in templates:
            keys = [f.field_key for f in template.fields]
            if not keys or any(not k.strip() for k in keys) or len(set(keys)) != len(keys):
                raise VisionError("INVALID_TEMPLATE", "Each template needs unique, nonempty field keys.")

        def extract(index: int) -> Stage1Result:
            image = images[index]

            def send(hint: str) -> dict[str, object]:
                prompt, schema = _instructions(templates)
                request = Stage1TransportRequest(self.config, prompt + hint, image.clean_png_bytes, schema)
                executor = ThreadPoolExecutor(max_workers=1)
                try:
                    future = executor.submit(self.transport, request)
                    return future.result(timeout=self.policy.timeout_sec)
                finally:
                    executor.shutdown(wait=False, cancel_futures=True)

            try:
                call = _ReadCall(image, self.policy, self._sleep)
                return call.read(send, lambda response: _parse(index, response, templates))
            except Exception as exc:
                return _failed(index, exc)

        if self.policy.max_workers > 1 and len(images) > 1:
            with ThreadPoolExecutor(max_workers=self.policy.max_workers) as pool:
                return list(pool.map(extract, range(len(images))))
        return [extract(i) for i in range(len(images))]


class FakeStage1Extractor:
    def __init__(
        self, results_by_tag: dict[str, Stage1Result | dict[str, object] | Exception] | None = None,
    ) -> None:
        self.results_by_tag = results_by_tag if results_by_tag is not None else {}

    def extract_photos(self, photos: Sequence[SafeImage],
                       templates: Sequence[TemplateSpec] = ()) -> list[Stage1Result]:
        images = tuple(validate_safe_image(photo) for photo in photos)
        results = []
        for index, image in enumerate(images):
            response = self.results_by_tag.get(image.tag, {"screen_type": "unknown", "text_top_direction": "top"})
            try:
                if isinstance(response, Exception):
                    raise response
                if isinstance(response, Stage1Result):
                    result = replace(response, photo_index=index)
                else:
                    result = _parse(index, response, templates)
            except Exception as exc:
                result = _failed(index, exc)
            results.append(result)
        return results
