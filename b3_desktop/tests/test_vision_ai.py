import ast
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import struct
import threading
import time
import zlib

from PIL import Image
import pytest

from b3_cropper.contracts import DEFAULT_GENERIC_SPEC, LocalCrop, ModelSpec, SafeImage, ScreenRule
from b3_vision_ai import (
    PRODUCTION_HARNESS_POLICY, AdapterVisionAI, EvalCaseResult, EvalSummary, FakeVisionAI,
    HarnessPolicy, ScreenEvalCase, VisionAIClient, VisionError, VisionTrace,
    evaluate_screen_harness, validate_safe_image,
)


@pytest.fixture
def clean():
    with BytesIO() as stream:
        Image.new("RGB", (2, 2)).save(stream, "PNG")
        return SafeImage("screen_00", stream.getvalue(), "a" * 64)


@pytest.fixture
def spec():
    return ModelSpec("BAM 1020", "dust", (
        ScreenRule("bam_cal", "CAL MASS", "x1000", (0.5, 2.0)),
        ScreenRule("flow", "LPM", expected_unit="LPM"),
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
    allowed = {"collections.abc", "concurrent.futures", "dataclasses", "json", "math",
               "re", "struct", "time", "typing"}
    network = {"urllib", "http", "socket", "requests", "httpx"}
    contracts = {
        "B3Error", "ConvertMode", "DEFAULT_GENERIC_SPEC", "ModelSpec", "PhotoValue",
        "SafeImage", "ScreenRule", "SpecMode", "ValueStatus",
        "DIRECTION_TO_ROT_CW", "Stage1Result", "TemplateSpec", "DefectType", "GateVerdict",
        "GateVerdictCode", "Stage3EnginePreset", "TileSheetBundle",
    }
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name):
                assert node.id != "LocalCrop", path
            if isinstance(node, ast.Attribute):
                assert node.attr != "LocalCrop", path
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = {a.name for a in node.names}
                assert "LocalCrop" not in names and "*" not in names, path
                modules = names if isinstance(node, ast.Import) else {node.module or ""}
                assert not {m.split(".")[0] for m in modules} & network, path
                if isinstance(node, ast.Import):
                    assert names <= allowed, path
                    continue
                if node.level:
                    assert node.level == 1 and node.module in {
                        "client", "harness", "lcd_stage1", "lcd_stage3_gate",
                    }, path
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
        ("+1.0306", "x1000", "needs_check", "UNKNOWN_SCREEN_TYPE"),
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
    assert set(schema["required"]) == set(_response("")) | {"observed_label", "observed_unit"}
    assert schema["properties"]["screen_type"]["enum"] == [*spec.allowed_screen_types, "unknown"]
    assert "- bam_cal: CAL MASS" in prompt and "- flow: LPM (단위: LPM)" in prompt
    assert all(key in prompt for key in ("unknown", "observed_label", "observed_unit", "is_clear", "reason"))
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
    assert fake.read_past_dates(clean) == [("", "failed")]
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


@pytest.mark.parametrize(("raw", "expected"), [
    ("2016년 06월 24일", "2016-06-24"), ("2016년 6월 4일", "2016-06-04"),
    ("2024. 3. 5.", "2024-03-05"), ("2000. 2. 29.", "2000-02-29"),
    ("2024.3-5", None), ("1900년 2월 29일", None), ("2025-4-31", None),
])
def test_date_formats(clean, raw, expected):
    client = FakeVisionAI(past_dates_by_tag={clean.tag: [(raw, True)]})
    assert client.read_past_dates(clean) == [(expected or raw, "auto" if expected else "needs_check")]


def test_discovery_schema_and_ambiguous_candidates(clean):
    client = AdapterVisionAI(lambda *args: dict(_response("1", "observed"), has_multiple_candidates=True))
    prompt, schema = client.build_screen_prompt(DEFAULT_GENERIC_SPEC)
    assert all(s in prompt for s in ("미등록", "generic", DEFAULT_GENERIC_SPEC.screen_rules[0].target_label,
                                    "6자리", "날짜", "시각", "환산", "has_multiple_candidates"))
    properties = schema["properties"]
    assert properties["screen_type"] == {"type": "string"}
    assert properties["has_multiple_candidates"] == {"type": "boolean"}
    assert set(schema["required"]) == set(properties) == {
        "screen_type", "raw_value", "is_clear", "reason", "observed_label", "observed_unit",
        "has_multiple_candidates",
    }
    value, = client.read_screens((clean,), DEFAULT_GENERIC_SPEC)
    assert (value.status, value.reason, value.matched_screen_type) == ("needs_check", "MULTIPLE_CANDIDATES", "observed")
    trace, = client.last_traces
    assert trace.spec_mode == "open_discovery" and trace.matched_screen_type == "observed"


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize(("expected", "observed", "reason"), [
    ("LPM", " lpm ", ""), ("LPM", "mg/m3", "UNIT_MISMATCH"), ("µg/㎥", "μg/m3", ""),
    ("℃", "C", ""), ("ℓ", "L", ""), ("LPM", "", ""),
])
def test_unit_evidence(clean, locked, expected, observed, reason):
    spec = ModelSpec("SYNTH" if locked else "GENERIC_DEFAULT", "generic",
                     (ScreenRule("flow", "LPM", expected_unit=expected),))
    client = FakeVisionAI(screens_by_tag={
        clean.tag: dict(_response(" +1.00 ", "flow"), observed_label=" Flow ", observed_unit=observed),
    })
    value, = client.read_screens((clean,), spec)
    assert (value.status, value.reason) == ("needs_check" if reason else "auto", reason)
    assert (value.raw_value, value.observed_unit, value.observed_label) == ("+1.00", observed.strip(), "Flow")


def test_guardrail_priority_and_missing_evidence(clean, spec):
    data = dict(_response("8", "invented", clear=False, reason="blur"), observed_unit="other")
    client = FakeVisionAI(screens_by_tag={clean.tag: data})
    value, = client.read_screens((clean,), spec)
    assert (value.status, value.reason, value.matched_screen_type) == ("needs_check", "blur", "unknown")
    discovery = ModelSpec("GENERIC_DEFAULT", "generic", (ScreenRule("flow", "F", "number", (0, 5), "F"),))
    data.update(screen_type=" ", has_multiple_candidates=True)
    for changes, expected in [
        ({}, "blur"), ({"is_clear": True, "reason": ""}, "MULTIPLE_CANDIDATES"),
        ({"has_multiple_candidates": False}, "OUT_OF_RANGE"), ({"raw_value": "3"}, "UNIT_MISMATCH"),
    ]:
        data.update(changes)
        value, = client.read_screens((clean,), discovery)
        assert (value.status, value.reason, value.matched_screen_type) == ("needs_check", expected, "flow")
    for model in (spec, discovery, replace(discovery, screen_rules=())):
        pred, = FakeVisionAI().read_screens((clean,), model)
        assert pred.status == "auto"
        assert pred.matched_screen_type == (model.screen_rules or DEFAULT_GENERIC_SPEC.screen_rules)[0].screen_type


@pytest.mark.parametrize("bad", [None, [], {}, {"raw_value": "1"}, {"is_clear": True},
    *[dict(_response("1"), **{key: value}) for key, value in (
        ("raw_value", 1), ("is_clear", 1), ("reason", None), ("observed_label", []),
        ("observed_unit", False), ("has_multiple_candidates", 0), ("screen_type", 5),
    )],
])
def test_schema_repair_screen(clean, spec, bad):
    prompts = []

    def transport(prompt, data, schema):
        prompts.append(prompt)
        return bad if len(prompts) == 1 else _response("1")

    client = AdapterVisionAI(transport)
    result, = client.read_screens((clean,), spec)
    first, repaired = prompts
    assert "[SCHEMA_REPAIR_HINT]" not in first
    assert repaired.startswith(first) and "[SCHEMA_REPAIR_HINT]" in repaired
    assert "ValueError" in repaired and "JSON" in repaired
    assert result.status == "auto"
    trace, = client.last_traces
    assert isinstance(trace, VisionTrace)
    assert (trace.attempts, trace.spec_mode, trace.model_code) == (2, "enum_locked", spec.model_code)
    assert (trace.operation, trace.status, trace.image_tag) == ("read_screens", "auto", clean.tag)


def test_date_and_field_schema_repair_and_trace_reset(clean):
    responses = iter([{}, {"dates": [{"raw_text": 1}]}, {"dates": []},
                      {"raw_text": "sample", "is_clear": None}, {"raw_text": "sample", "is_clear": True}])
    prompts = []

    def transport(prompt, data, schema):
        prompts.append(prompt)
        return next(responses)

    client = AdapterVisionAI(transport)
    assert client.read_past_dates(clean) == []
    trace, = client.last_traces
    assert (trace.operation, trace.attempts, trace.status) == ("read_past_dates", 3, "auto")
    assert client.read_field_crop(clean, "field") == ("sample", "auto")
    trace, = client.last_traces
    assert (trace.operation, trace.attempts, trace.status) == ("read_field_crop", 2, "auto")
    assert ["[SCHEMA_REPAIR_HINT]" in p for p in prompts] == [False, True, True, False, True]
    with pytest.raises(VisionError):
        client.read_screens((clean, b"invalid"), DEFAULT_GENERIC_SPEC)
    assert client.last_traces == []


@pytest.mark.parametrize(("error", "attempts"), [
    (TimeoutError(), 3), (ConnectionError(), 3), (RuntimeError(), 1),
    (VisionError("SYNTH", "test"), 1), (ValueError("transport configuration"), 1),
])
def test_transport_failure_retry_classification(clean, error, attempts):
    def transport(*args):
        raise error

    sleeps = []
    client = AdapterVisionAI(transport, policy=HarnessPolicy(backoff_sec=0.1), sleep_fn=sleeps.append)
    assert client.read_past_dates(clean) == [("", "failed")]
    trace, = client.last_traces
    assert (trace.status, trace.reason, trace.attempts) == ("failed", type(error).__name__, attempts)
    assert sleeps == [0.1, 0.2][:attempts - 1]


def test_transient_timeout_then_success(clean, spec):
    prompts, sleeps = [], []

    def transport(prompt, data, schema):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise TimeoutError()
        return _response("1")

    client = AdapterVisionAI(transport, policy=HarnessPolicy(backoff_sec=0.25), sleep_fn=sleeps.append)
    result, = client.read_screens((clean,), spec)
    assert result.status == "auto" and client.last_traces[0].attempts == 2
    assert len(prompts) == 2 and prompts[0] == prompts[1] and sleeps == [0.25]


def test_schema_retry_disabled(clean):
    client = AdapterVisionAI(lambda *args: {}, policy=HarnessPolicy(retry_on_schema_error=False))
    assert client.read_field_crop(clean, "field") == ("", "failed")
    trace, = client.last_traces
    assert (trace.attempts, trace.reason) == (1, "ValueError")


def test_wall_clock_timeout_isolated_from_next_photo(clean, spec):
    release = threading.Event()
    second = replace(clean, clean_png_bytes=_insert_chunk(clean.clean_png_bytes, b"tEXt", b"id\x00two"))

    def transport(prompt, data, schema):
        if data == clean.clean_png_bytes:
            release.wait(1)
        return _response("1")

    client = AdapterVisionAI(transport, policy=HarnessPolicy(max_retries=0, timeout_sec=0.05))
    start = time.perf_counter()
    try:
        first_value, second_value = client.read_screens((clean, second), spec)
        assert time.perf_counter() - start < 0.5
        assert first_value.status == "failed" and first_value.reason == "TimeoutError"
        assert second_value.status == "auto"
    finally:
        release.set()


def test_parallel_reads_bounded_and_reassembled(clean, spec):
    images = tuple(replace(img, clean_png_bytes=_insert_chunk(
        img.clean_png_bytes, b"tEXt", b"id\x00" + img.tag.encode())) for img in _screens(clean, 9))
    indices = {img.clean_png_bytes: i for i, img in enumerate(images)}
    first_wave = threading.Barrier(4)
    later_done = threading.Event()
    lock = threading.Lock()
    active = peak = 0
    completed = []

    def transport(prompt, data, schema):
        nonlocal active, peak
        index = indices[data]
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if index < 4:
                first_wave.wait(timeout=3)
            if index == 0:
                assert later_done.wait(timeout=3)
            if index == 5:
                raise RuntimeError("synthetic failure")
            return _response(str(index), "flow")
        finally:
            with lock:
                active -= 1
                completed.append(index)
            if index == 3:
                later_done.set()

    client = AdapterVisionAI(transport, policy=PRODUCTION_HARNESS_POLICY)
    results = client.read_screens(images, spec)
    assert peak == 4 and completed.index(3) < completed.index(0)
    assert [v.photo_index for v in results] == list(range(9))
    assert [v.raw_value for v in results] == [str(i) if i != 5 else "" for i in range(9)]
    assert results[5].status == "failed" and results[5].reason == "RuntimeError"
    assert [t.image_tag for t in client.last_traces] == [img.tag for img in images]
    assert [t.status for t in client.last_traces] == [v.status for v in results]
    assert all(t.attempts == 1 and t.elapsed_ms >= 0 for t in client.last_traces)


@pytest.mark.parametrize("settings", [
    {"max_workers": 0}, {"max_retries": -1}, {"timeout_sec": 0}, {"timeout_sec": float("nan")},
    {"backoff_sec": -0.1}, {"backoff_sec": float("inf")},
])
def test_invalid_policy(settings):
    with pytest.raises(ValueError):
        HarnessPolicy(**settings)


def test_eval_exact_matches_false_autos_and_safe_defers(clean, spec):
    images = _screens(clean, 8)
    client = FakeVisionAI(screens_by_tag={
        img.tag: _response("1.0", "unknown" if i == 2 else "flow", clear=i != 7)
        for i, img in enumerate(images)
    })
    cases = [ScreenEvalCase(img.tag, img, spec, raw, convert, screen)
             for img, (raw, convert, screen) in zip(images, [
                 ("1.0", "number", ""), ("1.0000000005", "number", "flow"),
                 (None, "number", ""), (None, "number", ""), ("2", "number", ""),
                 ("1", "x1000", ""), ("1", "number", "bam_cal"), ("1", "number", "flow"),
             ], strict=True)]
    summary = evaluate_screen_harness(client, cases)
    assert isinstance(summary, EvalSummary)
    assert (summary.total, summary.exact_matches, summary.exact_match_rate) == (8, 4, 0.5)
    assert (summary.false_auto_count, summary.false_auto_rate, summary.safe_defer_count) == (4, 0.5, 1)
    assert [r.case_id for r in summary.results] == [c.case_id for c in cases]
    assert [r.false_auto for r in summary.results] == [False] * 3 + [True] * 4 + [False]
    assert all(isinstance(r, EvalCaseResult) and r.latency_ms >= 0 for r in summary.results)
    assert summary.mean_latency_ms == pytest.approx(sum(r.latency_ms for r in summary.results) / 8)
    assert evaluate_screen_harness(client, []) == EvalSummary(0, 0, 0, 0, 0, 0, 0, ())
