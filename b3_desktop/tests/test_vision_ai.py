import ast
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import struct
import zlib

from PIL import Image
import pytest

from b3_cropper.contracts import DEFAULT_GENERIC_SPEC, LocalCrop, ModelSpec, SafeImage, ScreenRule
from b3_vision_ai import AdapterVisionAI, FakeVisionAI, VisionAIClient, VisionError, validate_safe_image


@pytest.fixture
def clean():
    with BytesIO() as stream:
        Image.new("RGB", (2, 2)).save(stream, "PNG")
        return SafeImage("screen_00", stream.getvalue(), "a" * 64)


@pytest.fixture
def spec():
    return ModelSpec("BAM 1020", "dust", (
        ScreenRule("bam_cal", "CAL MASS", "x1000", (0.5, 2.0)),
        ScreenRule("flow", "LPM"),
    ))


def _insert_chunk(png, kind, payload):
    chunk = struct.pack(">I", len(payload)) + kind + payload
    crc = struct.pack(">I", zlib.crc32(kind + payload))
    return png[:-12] + chunk + crc + png[-12:]


def _screens(clean, n):
    return tuple(replace(clean, tag=f"screen_{i:02}") for i in range(n))


def _response(value, screen_type="bam_cal", clear=True, reason=""):
    return {"screen_type": screen_type, "raw_value": value, "is_clear": clear, "reason": reason}


def test_ast_isolation_no_localcrop_and_no_network_imports():
    package = Path(__file__).resolve().parents[1] / "b3_vision_ai"
    allowed = {"dataclasses", "json", "math", "re", "struct", "typing", "collections.abc"}
    contracts = {
        "B3Error", "ConvertMode", "DEFAULT_GENERIC_SPEC", "ModelSpec", "PhotoValue",
        "SafeImage", "ScreenRule", "ValueStatus",
    }
    public = {"AdapterVisionAI", "FakeVisionAI", "VisionAIClient", "VisionError", "validate_safe_image"}
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert {alias.name for alias in node.names} <= allowed, path
            elif isinstance(node, ast.ImportFrom):
                names = {alias.name for alias in node.names}
                if node.level:
                    assert path == package / "__init__.py"
                    assert node.level == 1 and node.module == "client" and names <= public
                elif node.module == "b3_cropper.contracts":
                    assert names <= contracts, path
                else:
                    assert node.module in allowed and "*" not in names, path


def test_safe_image_guard_blocks_raw_paths_localcrop_and_exif_png(clean):
    png = clean.clean_png_bytes
    bad_inputs = [
        "synthetic.png", Path("synthetic.png"), png, {}, object.__new__(LocalCrop),
        replace(clean, source_sha256="0" * 63), replace(clean, source_sha256="g" * 64),
        replace(clean, clean_png_bytes=b"other"), replace(clean, clean_png_bytes=png[:-1]),
        replace(clean, clean_png_bytes=png + b"trailing"),
        replace(clean, clean_png_bytes=png[:-12]),
    ]
    for kind, payload in [
        (b"eXIf", b"synthetic"),
        (b"tEXt", b"comment\0eXiF"),
        (b"zTXt", b"comment\0\0" + zlib.compress(b"Exif")),
        (b"iTXt", b"comment\0\0\0\0\0Exif"),
        (b"iTXt", b"comment\0\1\0\0\0" + zlib.compress(b"Exif")),
    ]:
        bad_inputs.append(replace(clean, clean_png_bytes=_insert_chunk(png, kind, payload)))

    sent = []
    fake = FakeVisionAI()
    adapter = AdapterVisionAI(lambda *args: sent.append(args))
    for client in (fake, adapter):
        for invalid in bad_inputs:
            for method, args in [
                (client.read_past_dates, (invalid,)),
                (client.read_field_crop, (invalid, "field")),
                (client.read_screens, ((clean, invalid), DEFAULT_GENERIC_SPEC)),
            ]:
                with pytest.raises(VisionError) as exc:
                    method(*args)
                assert exc.value.code == "UNSAFE_IMAGE_INPUT"
    assert fake.calls == sent == []
    with_text = replace(clean, clean_png_bytes=_insert_chunk(png, b"tEXt", b"comment\0synthetic"))
    assert validate_safe_image(with_text) is with_text


def test_screen_order_preservation_convert_mode_and_valid_range(clean, spec):
    fake = FakeVisionAI(screens_by_tag={
        "screen_00": _response("0.869"),
        "screen_01": _response("3.500"),
        "screen_02": _response("", clear=False, reason="blank"),
        "screen_03": _response("  -0.012  ", "flow"),
        "screen_04": _response("+1.0306", "unknown"),
    })
    images = _screens(clean, 5)
    result = fake.read_screens(images, spec)
    assert [p.photo_index for p in result] == list(range(5))
    assert [(p.raw_value, p.convert, p.status, p.reason) for p in result] == [
        ("0.869", "x1000", "auto", ""),
        ("3.500", "x1000", "needs_check", "OUT_OF_RANGE"),
        ("", "x1000", "needs_check", "blank"),
        ("-0.012", "number", "auto", ""),
        ("+1.0306", "x1000", "auto", ""),
    ]
    assert fake.calls == [("read_screens", image.tag, spec.model_code) for image in images]


def test_per_photo_timeout_isolation_keeps_batch_alive(clean, spec):
    fake = FakeVisionAI(screens_by_tag={"screen_01": TimeoutError("API timeout")})
    result = fake.read_screens(_screens(clean, 4), spec)
    assert [p.photo_index for p in result] == list(range(4))
    assert [p.status for p in result] == ["auto", "failed", "auto", "auto"]
    assert (result[1].raw_value, result[1].convert, result[1].reason) == ("", "x1000", "TimeoutError")
    assert len(fake.calls) == 4


def test_range_endpoints_and_unclear_numeric_reading(clean, spec):
    fake = FakeVisionAI(screens_by_tag={
        "screen_00": _response("0.500"),
        "screen_01": _response("2.000"),
        "screen_02": _response("1.250", clear=False, reason="흐림"),
    })
    result = fake.read_screens(_screens(clean, 3), spec)
    assert [(p.status, p.reason) for p in result] == [
        ("auto", ""), ("auto", ""), ("needs_check", "흐림"),
    ]


def test_past_dates_normalization_and_adapter_prompt_schema(clean, spec):
    fake = FakeVisionAI(past_dates_by_tag={clean.tag: [
        ("2024. 3. 5", True), ("2025-10-20", True), ("판독불가", False),
    ]})
    assert fake.read_past_dates(clean) == [
        ("2024-03-05", "auto"), ("2025-10-20", "auto"), ("판독불가", "needs_check"),
    ]
    assert fake.calls == [("read_past_dates", clean.tag, "")]

    sent = []

    def transport(prompt, data, schema):
        sent.append((prompt, data, schema))
        return _response("0.869")

    adapter = AdapterVisionAI(transport)
    assert isinstance(fake, VisionAIClient) and isinstance(adapter, VisionAIClient)
    value, = adapter.read_screens((clean,), spec)
    assert (value.raw_value, value.convert, value.status) == ("0.869", "x1000", "auto")
    (prompt, data, schema), = sent
    assert all(term in prompt for term in ("CAL MASS", "LPM", "6자리", "날짜", "시각"))
    assert data is clean.clean_png_bytes
    assert set(schema["required"]) == set(_response(""))
    assert schema["properties"]["is_clear"] == {"type": "boolean"}


def test_adapter_fields_and_calendar_dates(clean):
    row = {"raw_text": "2024/2/29", "is_clear": True}

    def transport(prompt, data, schema):
        if "dates" in schema["properties"]:
            return {"dates": [row, dict(row, raw_text="1900-2-29"), dict(row, is_clear=False)]}
        return row

    adapter = AdapterVisionAI(transport)
    assert adapter.read_past_dates(clean) == [
        ("2024-02-29", "auto"), ("1900-2-29", "needs_check"), ("2024/2/29", "needs_check")
    ]
    assert adapter.read_field_crop(clean, "start_date") == ("2024-02-29", "auto")
    assert adapter.read_field_crop(clean, "field") == ("2024/2/29", "auto")
    row["raw_text"] = "2025-4-31"
    assert adapter.read_field_crop(clean, "end_date") == ("2025-4-31", "needs_check")
    row["raw_text"] = " "
    assert adapter.read_field_crop(clean, "field") == (" ", "needs_check")


def test_errors_and_empty_rule_fallback(clean):
    fake = FakeVisionAI(
        past_dates_by_tag={clean.tag: RuntimeError()},
        fields_by_tag={clean.tag: TimeoutError()},
    )
    assert fake.read_past_dates(clean) == []
    assert fake.read_field_crop(clean, "field") == ("", "failed")
    assert fake.calls[-1] == ("read_field_crop", clean.tag, "field")
    responses = iter([RuntimeError(), *map(_response, ("nan", "inf", "측정중", "1.0"))])

    def transport(prompt, data, schema):
        assert DEFAULT_GENERIC_SPEC.screen_rules[0].target_label in prompt
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    adapter = AdapterVisionAI(transport)
    result = adapter.read_screens(_screens(clean, 5), replace(DEFAULT_GENERIC_SPEC, screen_rules=()))
    assert [p.convert for p in result] == ["number"] * 5
    assert [p.status for p in result] == ["failed", "needs_check", "needs_check", "needs_check", "auto"]
    assert all(p.reason == "UNCLEAR_OR_NON_NUMERIC" for p in result[1:4])
