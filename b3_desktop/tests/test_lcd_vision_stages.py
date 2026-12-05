import ast
from dataclasses import fields, replace
from io import BytesIO
from pathlib import Path
from threading import Event

from PIL import Image
import pytest

from b3_cropper.contracts import (
    GateVerdict, SafeImage, Stage1Result, TemplateFieldSpec, TemplateSpec, TileSheetBundle,
)
from b3_vision_ai import (
    GEMINI_FLASH_LOW_STAGE3_CONFIG, SOL_MEDIUM_STAGE3_CONFIG,
    AdapterStage1Extractor, AdapterStage3QualityGate, FakeStage1Extractor, FakeStage3QualityGate,
    HarnessPolicy, Stage1Config, Stage1Extractor, Stage1TransportRequest, Stage3Config,
    Stage3QualityGate, Stage3TransportRequest, VisionError, box1000_to_ltrb,
)


def photo(n):
    with BytesIO() as stream:
        Image.new("RGB", (2, 2), (n, 0, 0)).save(stream, "PNG")
        return SafeImage(f"photo_{n}", stream.getvalue(), "a" * 64)


def sheet(n, *slots):
    return TileSheetBundle(f"local_sheet_{n}", photo(n).clean_png_bytes,
                           tuple((slot, f"local_chunk_{n}_{slot}") for slot in slots))


def screen(name="synthetic_panel", direction="right", **extra):
    return dict(screen_type=name, text_top_direction=direction, lcd_box_1000=[100, 200, 500, 800], **extra)


def item(slot, decision="PASS", defect="none"):
    return {"slot": slot, "decision": decision, "defect_type": defect}


def test_import_isolation_and_blind_gate():
    package = Path(__file__).resolve().parents[1] / "b3_vision_ai"
    stdlib = {"collections.abc", "concurrent.futures", "dataclasses", "json", "math", "re",
              "struct", "time", "typing"}
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if path.name == "lcd_stage3_gate.py":
            for name in ("ai_raw_value", "DeviceRecord", "serial_no", "device_name", "template_key"):
                assert name not in source
        for node in ast.walk(ast.parse(source)):
            assert "LocalCrop" not in (getattr(node, "id", None), getattr(node, "attr", None))
            if isinstance(node, ast.Import):
                assert all(alias.name in stdlib for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert all(alias.name not in {"LocalCrop", "*"} for alias in node.names)
                if node.level:
                    assert node.level == 1 and node.module in {"client", "harness", "lcd_stage1", "lcd_stage3_gate"}
                else:
                    assert node.module in stdlib | {"b3_cropper.contracts"}


def test_box_reorders_axes_and_scales_once():
    assert box1000_to_ltrb([100, 200, 500, 800]) == (0.2, 0.1, 0.8, 0.5)
    assert box1000_to_ltrb((0, 0.5, 1000, 1000)) == (0.0005, 0, 1, 1)


@pytest.mark.parametrize("box", [
    [True, 0, 500, 500], [0, 0, False, 500], ["1", 0, 5, 5], [0, 0, 5],
    [5, 0, 1, 5], [0, 5, 5, 1], [0, 0, 0, 1], [0, 0, 1, 0],
    [-1, 0, 5, 5], [0, 0, 5, 1001], [0, float("nan"), 5, 5], [0, 0, float("inf"), 5],
    [0, 0, 5, 10 ** 400], None, "1234",
])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        box1000_to_ltrb(box)


@pytest.mark.parametrize("settings", [{"max_output_tokens": 255}, {"temperature": -0.01},
                                      {"temperature": float("inf")}, {"temperature": float("nan")}])
def test_invalid_stage1_config(settings):
    with pytest.raises(ValueError):
        Stage1Config(**settings)


@pytest.mark.parametrize("direction,rotation", [("top", 0), ("right", 270), ("bottom", 180), ("left", 90)])
def test_discovery_request_and_geometry(direction, rotation):
    requests = []
    image = photo(1)

    def send(request):
        requests.append(request)
        return screen(direction=direction, values={"unused": "123"})

    config = Stage1Config(max_output_tokens=256)
    adapter = AdapterStage1Extractor(send, config=config)
    assert isinstance(adapter, Stage1Extractor)
    result, = adapter.extract_photos([image])
    assert result == Stage1Result(0, "synthetic_panel", direction, rotation, (.2, .1, .8, .5), (), "discovery")
    request, = requests
    assert isinstance(request, Stage1TransportRequest)
    assert request.config is config and request.png_bytes is image.clean_png_bytes
    assert set(request.json_schema["required"]) == {"screen_type", "text_top_direction", "lcd_box_1000"}
    assert "enum" not in request.json_schema["properties"]["screen_type"]
    assert "values" not in request.json_schema["properties"]


@pytest.fixture
def templates():
    box = (0., 0., 1., 1.)
    return (TemplateSpec("panel_a", fields=(TemplateFieldSpec("aa", "ROW A", box),)),
            TemplateSpec("panel_b", fields=(TemplateFieldSpec("bb", "ROW B", box),
                                            TemplateFieldSpec("cc", "ROW C", box))))


def test_registered_request_and_raw_field_order(templates):
    requests = []

    def send(request):
        requests.append(request)
        return screen("panel_b", values={"extra": "skip", "bb": "  -01.0300  "})

    result, = AdapterStage1Extractor(send).extract_photos([photo(1)], templates)
    assert result == Stage1Result(0, "panel_b", "right", 270, (.2, .1, .8, .5),
                                  (("bb", "-01.0300"), ("cc", "")), "ok")
    request, = requests
    assert request.json_schema["properties"]["screen_type"]["enum"] == ["panel_a", "panel_b", "unknown"]
    assert "values" in request.json_schema["required"]
    for term in ("aa: ROW A", "bb: ROW B", "cc: ROW C", "nameplate", "sticker", "exterior", "standard film"):
        assert term in request.prompt


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("box,expected", [(None, None), ([100, 200, 500, 800], (.2, .1, .8, .5))])
def test_non_lcd_unknown_has_no_values(registered, box, expected, templates):
    response = {"screen_type": "unknown", "text_top_direction": "left", "lcd_box_1000": box,
                "values": {"sticker": "001"}}
    result, = AdapterStage1Extractor(lambda _: response).extract_photos([photo(1)], templates if registered else ())
    assert result == Stage1Result(0, "unknown", "left", 90, expected, (), "unknown")


@pytest.mark.parametrize("invalid", [
    None, {}, screen("unregistered", values={}), screen("panel_a", direction="up", values={}),
    screen("panel_a"), screen("panel_a", values=[]), screen("panel_a", values={"aa": 4}),
    dict(screen("panel_a", values={}), lcd_box_1000=[False, 0, 5, 5]),
])
def test_stage1_schema_repair(invalid, templates):
    requests = []

    def send(request):
        requests.append(request)
        return invalid if len(requests) == 1 else screen("panel_a", values={"aa": "+0.00"})

    sleeps = []
    adapter = AdapterStage1Extractor(send, policy=HarnessPolicy(max_retries=1, backoff_sec=.25),
                                     sleep_fn=sleeps.append)
    result, = adapter.extract_photos([photo(1)], templates[:1])
    assert result.raw_values == (("aa", "+0.00"),)
    first, second = requests
    assert second.prompt.startswith(first.prompt) and "[SCHEMA_REPAIR_HINT]" in second.prompt
    assert sleeps == [.25]


def test_parallel_stage1_reassembles_by_photo_index():
    images = [photo(n) for n in range(3)]
    indices = {image.clean_png_bytes: i for i, image in enumerate(images)}
    second_done = Event()

    def send(request):
        n = indices[request.png_bytes]
        if n == 0:
            assert second_done.wait(2)
        if n == 1:
            second_done.set()
            raise RuntimeError("synthetic failure")
        return screen(f"panel_{n}")

    adapter = AdapterStage1Extractor(send, policy=HarnessPolicy(max_workers=2))
    results = adapter.extract_photos(images)
    assert [(r.photo_index, r.screen_type, r.status, r.error_reason) for r in results] == [
        (0, "panel_0", "discovery", ""), (1, "", "failed", "RuntimeError"), (2, "panel_2", "discovery", ""),
    ]


def test_stage1_deadline_retries_and_isolates_one_photo():
    blocked, good = photo(0), photo(1)
    release = Event()
    finished = Event()
    attempts = []

    def send(request):
        attempts.append(request.png_bytes)
        if request.png_bytes == blocked.clean_png_bytes:
            release.wait(2)
            finished.set()
        return screen()

    adapter = AdapterStage1Extractor(send, policy=HarnessPolicy(max_retries=1, timeout_sec=.1))
    try:
        first, second = adapter.extract_photos([blocked, good])
        assert first == Stage1Result(0, "", status="failed", error_reason="TimeoutError")
        assert second.status == "discovery" and second.photo_index == 1
        assert attempts == [blocked.clean_png_bytes, blocked.clean_png_bytes, good.clean_png_bytes]
        assert not finished.is_set()
    finally:
        release.set()


def test_both_stages_validate_the_entire_batch_before_any_transport():
    calls = []
    image = photo(1)
    bundle = sheet(1, "A")
    for action, batch in [
        (AdapterStage1Extractor(calls.append).extract_photos, [image, replace(image, source_sha256="bad")]),
        (AdapterStage3QualityGate(calls.append).evaluate_sheets, [bundle, replace(bundle, sheet_png_bytes=b"bad")]),
    ]:
        with pytest.raises(VisionError) as exc:
            action(batch)
        assert exc.value.code == "UNSAFE_IMAGE_INPUT"
    assert calls == []


@pytest.mark.parametrize("tokens", [1599, 3001, 1600.5])
def test_stage3_invalid_token_budget(tokens):
    with pytest.raises(ValueError):
        Stage3Config(max_output_tokens=tokens)


@pytest.mark.parametrize("preset,model,effort", [
    ("sol_medium", "gpt-6.2-sol", "medium"), ("gemini_flash_low", "gemini-3.8-flash", "low"),
])
def test_blind_request_and_presets(preset, model, effort):
    assert [Stage3Config(max_output_tokens=n).max_output_tokens for n in (1600, 3000)] == [1600, 3000]
    config = Stage3Config.from_preset(preset)
    assert config == (SOL_MEDIUM_STAGE3_CONFIG if preset == "sol_medium" else GEMINI_FLASH_LOW_STAGE3_CONFIG)
    assert (config.model, config.reasoning_effort, config.thinking_level, config.image_detail,
            config.temperature, config.max_output_tokens) == (model, effort, "low", "high", 0.0, 2000)
    bundle = sheet(1, "A", "B")
    requests = []

    def send(request):
        requests.append(request)
        return {"items": [item("B"), item("A")]}

    gate = AdapterStage3QualityGate(send, config=None if preset == "sol_medium" else config)
    assert isinstance(gate, Stage3QualityGate)
    assert gate.evaluate_sheets([bundle]) == {c: GateVerdict(c, "PASS", "none", "pass") for _, c in bundle.slot_to_chunk_id}
    request, = requests
    assert isinstance(request, Stage3TransportRequest) and request.config == config
    assert {f.name for f in fields(request)} == {"prompt", "json_schema", "sheet_png_bytes", "config"}
    assert request.sheet_png_bytes is bundle.sheet_png_bytes
    for term in ("Do NOT read, decode, or transcribe", "A, B", "TOP: original 88px color patch",
                 "Color-SVD 4-Band", "white <0.18", "orange 0.18..0.58", "violet 0.58..0.78",
                 "dark navy >=0.78", "1:1", "main central numeric/symbol row", "clipped edge", "dot-matrix"):
        assert term in request.prompt
    assert "local_" not in request.prompt and "local_" not in str(request.json_schema)
    props = request.json_schema["properties"]["items"]["items"]["properties"]
    assert props == {
        "slot": {"type": "string", "enum": ["A", "B"]},
        "decision": {"type": "string", "enum": ["PASS", "FAIL"]},
        "defect_type": {"type": "string", "enum": ["none", "ghost_or_faded", "blur_smear", "glare_or_cutoff"]},
    }


@pytest.mark.parametrize("bad", [
    *[item("A", d) for d in ("false", "true", False, True, "pass", None)],
    *[item("A", defect=d) for d in ("other", "false", False, True, None)],
    {"slot": "A", "decision": "PASS"}, {"slot": "A", "defect_type": "none"},
])
def test_stage3_invalid_literal_fails_only_its_slot(bad):
    bundle = sheet(1, "A", "B")
    result = AdapterStage3QualityGate(lambda _: {"items": [bad, item("B")]}).evaluate_sheets([bundle])
    assert result == {"local_chunk_1_A": GateVerdict("local_chunk_1_A", "FAIL", "ghost_or_faded", "unverified"),
                      "local_chunk_1_B": GateVerdict("local_chunk_1_B", "PASS", "none", "pass")}


@pytest.mark.parametrize("decision,defect,expected_defect", [
    *[(d, f, f) for d in ("PASS", "FAIL") for f in ("ghost_or_faded", "blur_smear", "glare_or_cutoff")],
    ("FAIL", "none", "ghost_or_faded"),
])
def test_stage3_defect_codes(decision, defect, expected_defect):
    bundle = sheet(1, "A")
    response = {"items": [item("A", decision, defect)]}
    result = AdapterStage3QualityGate(lambda _: response).evaluate_sheets([bundle])
    assert result["local_chunk_1_A"] == GateVerdict("local_chunk_1_A", "FAIL", expected_defect, f"fail_{expected_defect}")


def test_stage3_duplicate_missing_and_inactive_slots():
    bundle = sheet(2, "A", "B", "C")
    response = {"items": [item("A"), item("X"), item("C"), item("A", "FAIL", "blur_smear"),
                          item("A"), item(["B"]), {"decision": "PASS"}, None]}
    result = AdapterStage3QualityGate(lambda _: response).evaluate_sheets([bundle])
    assert result == {c: GateVerdict(c, "PASS", "none", "pass") if slot == "C" else
                      GateVerdict(c, "FAIL", "ghost_or_faded", "unverified") for slot, c in bundle.slot_to_chunk_id}


@pytest.mark.parametrize("failure", ["deadline", "exception", "invalid_items"])
def test_bad_sheet_fails_closed_and_other_sheet_survives(failure):
    bad, good = sheet(1, "A", "B"), sheet(2, "A")
    release = Event()
    finished = Event()
    bad_calls = []

    def send(request):
        if request.sheet_png_bytes == bad.sheet_png_bytes:
            bad_calls.append(request)
            if failure == "deadline":
                release.wait(2)
                finished.set()
            elif failure == "exception":
                raise ConnectionError()
            else:
                return {"items": {}}
        return {"items": [item(slot) for slot in ("A", "B")]}

    gate = AdapterStage3QualityGate(send, policy=HarnessPolicy(max_workers=2, max_retries=1, timeout_sec=.1))
    try:
        result = gate.evaluate_sheets([bad, good])
        assert len(bad_calls) == 2
        assert not finished.is_set()
        assert result == {
            "local_chunk_1_A": GateVerdict("local_chunk_1_A", "FAIL", "ghost_or_faded", "unverified"),
            "local_chunk_1_B": GateVerdict("local_chunk_1_B", "FAIL", "ghost_or_faded", "unverified"),
            "local_chunk_2_A": GateVerdict("local_chunk_2_A", "PASS", "none", "pass"),
        }
    finally:
        release.set()


def test_ambiguous_local_slot_cannot_verify_either_chunk():
    bundle = replace(sheet(1), slot_to_chunk_id=(("A", "first"), ("A", "second"), ("B", "third")))
    gate = AdapterStage3QualityGate(lambda _: {"items": [item("A"), item("B")]})
    result = gate.evaluate_sheets([bundle])
    assert result == {
        "first": GateVerdict("first", "FAIL", "ghost_or_faded", "unverified"),
        "second": GateVerdict("second", "FAIL", "ghost_or_faded", "unverified"),
        "third": GateVerdict("third", "PASS", "none", "pass"),
    }


def test_offline_fakes_and_empty_batches():
    images = [photo(i) for i in range(4)]
    canned = Stage1Result(42, "test_panel", status="discovery")
    extractor = FakeStage1Extractor({"photo_0": canned, "photo_1": screen(), "photo_2": TimeoutError()})
    assert isinstance(extractor, Stage1Extractor)
    assert extractor.extract_photos(images) == [
        replace(canned, photo_index=0),
        Stage1Result(1, "synthetic_panel", "right", 270, (.2, .1, .8, .5), (), "discovery"),
        Stage1Result(2, "", status="failed", error_reason="TimeoutError"), Stage1Result(3, "unknown", status="unknown"),
    ]
    bundle = sheet(1, "A", "B")
    verdict = GateVerdict("local_chunk_1_A", "FAIL", "blur_smear", "fail_blur_smear")
    gate = FakeStage3QualityGate({verdict.chunk_id: verdict}, errors_by_sheet={"local_sheet_2": RuntimeError("test")})
    assert isinstance(gate, Stage3QualityGate)
    assert gate.evaluate_sheets([bundle]) == {verdict.chunk_id: verdict,
                                              "local_chunk_1_B": GateVerdict("local_chunk_1_B", "PASS", "none", "pass")}
    with pytest.raises(RuntimeError, match="test"):
        gate.evaluate_sheets([sheet(2, "A")])
    calls = []
    assert AdapterStage1Extractor(calls.append).extract_photos([]) == []
    assert AdapterStage3QualityGate(calls.append).evaluate_sheets([sheet(1)]) == {}
    assert calls == []
