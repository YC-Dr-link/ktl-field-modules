import ast
import hashlib
import struct
import zlib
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
from b3_vision_ai import lcd_stage3_gate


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


@pytest.mark.parametrize("bad", ["R1C10", b"R1C1", None, {"R1C1"}, [1], [[]], ["R1C2"], ["r1c1"]])
def test_veto_slots_are_validated_before_any_transport(bad):
    good = sheet(1, "R1C1")
    invalid = replace(sheet(2, "R1C1"), blur_veto_slots=bad)
    def unexpected(_):
        pytest.fail("transport ran before validation")
    for gate in (FakeStage3QualityGate(), AdapterStage3QualityGate(unexpected)):
        with pytest.raises(VisionError) as error:
            gate.evaluate_sheets([good, invalid])
        assert error.value.code == "INVALID_SLOT_LABEL"


@pytest.mark.parametrize("sequence", [list, tuple])
def test_fake_and_adapter_apply_same_local_veto(sequence):
    bundle = replace(sheet(1, "R1C1", "R1C10"), blur_veto_slots=sequence(["R1C10"]))
    clear, vetoed = (chunk for _, chunk in bundle.slot_to_chunk_id)
    fake = FakeStage3QualityGate({vetoed: GateVerdict(vetoed, "PASS", "none", "pass")})
    adapter = AdapterStage3QualityGate(lambda _: {"items": [item("R1C1")]})
    assert fake.evaluate_sheets([bundle]) == adapter.evaluate_sheets([bundle]) == {
        clear: GateVerdict(clear, "PASS", "none", "pass"),
        vetoed: GateVerdict(vetoed, "FAIL", "blur_smear", "fail_blur_smear"),
    }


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
        return screen(direction=direction, values={})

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
        return screen("panel_b", values={"aa": "skip", "bb": "  -01.0300  "})

    result, = AdapterStage1Extractor(send).extract_photos([photo(1)], templates)
    assert result == Stage1Result(0, "panel_b", "right", 270, (.2, .1, .8, .5),
                                  (("bb", "-01.0300"), ("cc", "")), "ok")
    request, = requests
    assert request.json_schema["properties"]["screen_type"]["enum"] == ["panel_a", "panel_b", "unknown"]
    assert "values" in request.json_schema["required"]
    for term in ("aa: ROW A", "bb: ROW B", "cc: ROW C", "nameplate", "sticker", "exterior", "standard film"):
        assert term in request.prompt


def test_registered_prompt_binds_identical_labels_to_upright_boxes():
    left = (0.1, 0.2, 0.4, 0.5)
    right = (0.6, 0.2, 0.9, 0.5)
    prompts = []

    def send(request):
        prompts.append(request.prompt)
        return screen("panel", values={})

    adapter = AdapterStage1Extractor(send)
    for first, second in ((left, right), (right, left)):
        template = TemplateSpec("panel", fields=(TemplateFieldSpec("a", "Value", first),
                                                 TemplateFieldSpec("b", "Value", second)))
        adapter.extract_photos([photo(1)], [template])
    left_text = "upright_rel_box=[0.100, 0.200, 0.400, 0.500]"
    right_text = "upright_rel_box=[0.600, 0.200, 0.900, 0.500]"
    assert prompts[0] != prompts[1]
    for prompt, a, b in ((prompts[0], left_text, right_text), (prompts[1], right_text, left_text)):
        assert f"a: Value {a}" in prompt and f"b: Value {b}" in prompt
        assert "(left, top, right, bottom) in 0..1 inside the detected LCD panel" in prompt
        assert "after rotating text_top_direction upright" in prompt


@pytest.mark.parametrize("key", ["unknown", "  UnKnOwN\t"])
def test_stage1_rejects_reserved_key_before_transport(key, templates):
    calls = []
    adapter = AdapterStage1Extractor(calls.append)
    with pytest.raises(VisionError, match="Template key 'unknown' is reserved") as exc:
        adapter.extract_photos([photo(1)], (*templates, TemplateSpec(key)))
    assert exc.value.code == "INVALID_TEMPLATE_KEY"
    assert calls == []


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("box,expected", [(None, None), ([100, 200, 500, 800], (.2, .1, .8, .5))])
def test_non_lcd_unknown_has_no_values(registered, box, expected, templates):
    response = {"screen_type": "unknown", "text_top_direction": "left", "lcd_box_1000": box,
                "values": {}}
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
    bundle = sheet(1, "R1C1")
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
    bundle = sheet(1, "R1C1", "R1C2")
    requests = []

    def send(request):
        requests.append(request)
        return {"items": [item("R1C2"), item("R1C1")]}

    gate = AdapterStage3QualityGate(send, config=None if preset == "sol_medium" else config)
    assert isinstance(gate, Stage3QualityGate)
    assert gate.evaluate_sheets([bundle]) == {c: GateVerdict(c, "PASS", "none", "pass") for _, c in bundle.slot_to_chunk_id}
    request, = requests
    assert isinstance(request, Stage3TransportRequest) and request.config == config
    assert {f.name for f in fields(request)} == {"prompt", "json_schema", "sheet_png_bytes", "config"}
    assert request.sheet_png_bytes is bundle.sheet_png_bytes
    for term in ("Do NOT read, decode, or transcribe", "R1C1, R1C2", "TOP: original 88px color patch",
                 "Color-SVD 4-Band", "white <0.18", "orange 0.18..0.58", "violet 0.58..0.78",
                 "dark navy >=0.78", "1:1", "main central numeric/symbol row", "clipped edge", "dot-matrix"):
        assert term in request.prompt
    assert "local_" not in request.prompt and "local_" not in str(request.json_schema)
    props = request.json_schema["properties"]["items"]["items"]["properties"]
    assert props == {
        "slot": {"type": "string", "enum": ["R1C1", "R1C2"]},
        "decision": {"type": "string", "enum": ["PASS", "FAIL"]},
        "defect_type": {"type": "string", "enum": ["none", "ghost_or_faded", "blur_smear", "glare_or_cutoff"]},
    }


@pytest.mark.parametrize("bad", [
    *[item("R1C1", d) for d in ("false", "true", False, True, "pass", None)],
    *[item("R1C1", defect=d) for d in ("other", "false", False, True, None)],
    {"slot": "R1C1", "decision": "PASS"}, {"slot": "R1C1", "defect_type": "none"},
])
def test_stage3_invalid_literal_fails_only_its_slot(bad):
    bundle = sheet(1, "R1C1", "R1C2")
    result = AdapterStage3QualityGate(lambda _: {"items": [bad, item("R1C2")]}).evaluate_sheets([bundle])
    assert result == {"local_chunk_1_R1C1": GateVerdict("local_chunk_1_R1C1", "FAIL", "ghost_or_faded", "unverified"),
                      "local_chunk_1_R1C2": GateVerdict("local_chunk_1_R1C2", "PASS", "none", "pass")}


@pytest.mark.parametrize("decision,defect,expected_defect", [
    *[(d, f, f) for d in ("PASS", "FAIL") for f in ("ghost_or_faded", "blur_smear", "glare_or_cutoff")],
    ("FAIL", "none", "ghost_or_faded"),
])
def test_stage3_defect_codes(decision, defect, expected_defect):
    bundle = sheet(1, "R1C1")
    response = {"items": [item("R1C1", decision, defect)]}
    result = AdapterStage3QualityGate(lambda _: response).evaluate_sheets([bundle])
    assert result["local_chunk_1_R1C1"] == GateVerdict("local_chunk_1_R1C1", "FAIL", expected_defect, f"fail_{expected_defect}")


def test_stage3_duplicate_missing_and_inactive_slots():
    bundle = sheet(2, "R1C1", "R1C2", "R1C3")
    response = {"items": [item("R1C1"), item("X"), item("R1C3"), item("R1C1", "FAIL", "blur_smear"),
                          item("R1C1"), item(["R1C2"]), {"decision": "PASS"}, None]}
    result = AdapterStage3QualityGate(lambda _: response).evaluate_sheets([bundle])
    assert result == {c: GateVerdict(c, "PASS", "none", "pass") if slot == "R1C3" else
                      GateVerdict(c, "FAIL", "ghost_or_faded", "unverified") for slot, c in bundle.slot_to_chunk_id}


@pytest.mark.parametrize("failure", ["deadline", "exception", "invalid_items"])
def test_bad_sheet_fails_closed_and_other_sheet_survives(failure):
    bad, good = sheet(1, "R1C1", "R1C2"), sheet(2, "R1C1")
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
        return {"items": [item(slot) for slot in ("R1C1", "R1C2")]}

    gate = AdapterStage3QualityGate(send, policy=HarnessPolicy(max_workers=2, max_retries=1, timeout_sec=.1))
    try:
        result = gate.evaluate_sheets([bad, good])
        assert len(bad_calls) == 2
        assert not finished.is_set()
        assert result == {
            "local_chunk_1_R1C1": GateVerdict("local_chunk_1_R1C1", "FAIL", "ghost_or_faded", "unverified"),
            "local_chunk_1_R1C2": GateVerdict("local_chunk_1_R1C2", "FAIL", "ghost_or_faded", "unverified"),
            "local_chunk_2_R1C1": GateVerdict("local_chunk_2_R1C1", "PASS", "none", "pass"),
        }
    finally:
        release.set()


@pytest.mark.parametrize("slots", [
    ("device=BAM; OCR=12.3",), ("R0C1",), ("R1C19",), ("R19C1",), ("R01C1",),
    ("R1C1\n",), (None,), ("R1C1", "R1C1"),
])
def test_invalid_or_duplicate_slot_rejects_batch_before_transport(slots):
    calls = []
    with pytest.raises(VisionError) as exc:
        AdapterStage3QualityGate(calls.append).evaluate_sheets([sheet(1, "R18C18"), sheet(2, *slots)])
    assert exc.value.code == "INVALID_SLOT_LABEL"
    assert calls == []


@pytest.mark.parametrize("kind,payload", [
    (b"tEXt", b"Comment\0device=BAM; OCR=12.3"),
    (b"zTXt", b"Comment\0\0" + zlib.compress(b"OCR=12.3")),
    (b"iTXt", b"Comment\0\0\0\0\0device=BAM"),
    (b"pHYs", struct.pack(">IIB", 72, 72, 1)),
    (b"PLTE", b"\0\0\0"),
])
def test_stage3_rejects_extra_png_chunks_before_transport(kind, payload):
    good = sheet(1, "R1C1")
    data = good.sheet_png_bytes
    chunk = struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    bad = replace(good, sheet_png_bytes=data[:33] + chunk + data[33:])
    calls = []
    with pytest.raises(VisionError, match="Stage 3 sheet PNG must not contain ancillary metadata chunks") as exc:
        AdapterStage3QualityGate(calls.append).evaluate_sheets([good, bad])
    assert exc.value.code == "UNSAFE_IMAGE_INPUT"
    assert calls == []


def test_stage3_uses_digest_of_original_png_bytes():
    for n in (1, 2):
        bundle = sheet(n, "R1C1")
        image = lcd_stage3_gate._validated_image(bundle)
        assert image.source_sha256 == hashlib.sha256(bundle.sheet_png_bytes).hexdigest()
    for length in (0, 55, 56, 63, 64, 119, 120, 255):
        data = bytes(range(length))
        assert lcd_stage3_gate._sheet_sha256(data) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("across_sheets", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_chunks_fail_closed_in_any_order(across_sheets, reverse):
    pairs = [("R1C1", "repeated"), ("R18C18", "repeated"), ("R1C2", "unique")]
    if across_sheets:
        sheets = [replace(sheet(1), slot_to_chunk_id=tuple(pairs[:1])),
                  replace(sheet(2), slot_to_chunk_id=tuple(pairs[1:]))]
        if reverse:
            sheets.reverse()
    else:
        if reverse:
            pairs.reverse()
        sheets = [replace(sheet(1), slot_to_chunk_id=tuple(pairs))]
    response = {"items": [item("R1C1", "FAIL", "blur_smear"), item("R18C18"), item("R1C2")]}
    for gate in (AdapterStage3QualityGate(lambda _: response, policy=HarnessPolicy(max_workers=2)),
                 FakeStage3QualityGate()):
        assert gate.evaluate_sheets(sheets) == {
            "repeated": GateVerdict("repeated", "FAIL", "ghost_or_faded", "unverified"),
            "unique": GateVerdict("unique", "PASS", "none", "pass"),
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
    bundle = sheet(1, "R1C1", "R1C2")
    verdict = GateVerdict("local_chunk_1_R1C1", "FAIL", "blur_smear", "fail_blur_smear")
    gate = FakeStage3QualityGate({verdict.chunk_id: verdict}, errors_by_sheet={"local_sheet_2": RuntimeError("test")})
    assert isinstance(gate, Stage3QualityGate)
    assert gate.evaluate_sheets([bundle]) == {verdict.chunk_id: verdict,
                                              "local_chunk_1_R1C2": GateVerdict("local_chunk_1_R1C2", "PASS", "none", "pass")}
    with pytest.raises(RuntimeError, match="test"):
        gate.evaluate_sheets([sheet(2, "R1C1")])
    calls = []
    assert AdapterStage1Extractor(calls.append).extract_photos([]) == []
    assert AdapterStage3QualityGate(calls.append).evaluate_sheets([sheet(1)]) == {}
    assert calls == []
