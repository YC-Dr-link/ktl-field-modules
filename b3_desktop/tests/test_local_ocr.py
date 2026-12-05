"""Synthetic document cells, including end-to-end checks with the packaged CPU model."""

import ast
import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from b3_cropper.contracts import LocalCrop
from b3_local_ocr import OCRError, OnnxLocalOCREngine, tight_crop
from b3_local_ocr import engine as engine_module


PACKAGE = Path(engine_module.__file__).parent
DEFAULT_MODEL = PACKAGE / "models" / "korean_PP-OCRv5_rec_mobile.onnx"
SAMPLES = {
    "maker": "(주)가나다계측",
    "device_name": "Met One Instruments",
    "model_code": "TEST-42",
    "approval_no": "제IASM-2021-00호",
    "approval_date": "2025-10-20",
    "serial_no": "SN-2024-0101",
    "acquisition_date": "2024-01-15",
}
AFFIX_SAMPLES = (
    ("제IAMS-2020-2호", "제", "호"),
    ("승인번호:IBAM-2024-1", "승인번호:", ""),
    ("No.IASM-2021-2호", "No.", "호"),
)


def load_test_font(size):
    for path in (
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("C:/Windows/Fonts/gulim.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


@pytest.fixture(scope="module")
def font():
    return load_test_font(32)


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("B3_OCR_MODEL_PATH", "").strip() and not DEFAULT_MODEL.is_file():
        pytest.skip(f"Packaged OCR model is missing: {DEFAULT_MODEL}")
    return OnnxLocalOCREngine(intra_threads=2)


@pytest.fixture
def session_factory(monkeypatch):
    factory = Mock()
    session = factory.return_value
    session.get_inputs.return_value = [Mock()]
    session.get_outputs.return_value = [Mock()]
    session.get_modelmeta.return_value.custom_metadata_map = {
        "character": "\n".join("ABCDEFGHIJMetOnX")
    }
    monkeypatch.setattr(engine_module.ort, "InferenceSession", factory)
    return factory


@pytest.fixture
def stub_engine(tmp_path, session_factory):
    path = tmp_path / "stub.onnx"
    path.touch()
    return OnnxLocalOCREngine(path)


def cell(key, image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return LocalCrop(key, stream.getvalue(), (0.0, 0.0, 1.0, 1.0))


def text_cell(key, text, font, size=(500, 68), *, prefix="", suffix="", mark=None):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.text((14, size[1] // 2), text, font=font, fill="black", anchor="lm")
    if mark is not None:
        draw.line(mark, fill="black", width=1)
    return replace(cell(key, image), strip_prefix=prefix, strip_suffix=suffix)


@pytest.fixture(scope="module")
def seven_cells():
    font = load_test_font(29)
    return tuple(text_cell(key, value, font) for key, value in SAMPLES.items())


def test_ast_contract_isolation_and_offline_imports():
    forbidden = {"sqlite3", "urllib", "http", "socket", "requests", "httpx", "rapidocr",
                 "rapidocr_onnxruntime", "urllib3", "huggingface_hub"}
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                if node.module == "b3_cropper.contracts":
                    assert {a.name for a in node.names} <= {"B3Error", "LocalCrop", "ValueStatus"}
            else:
                continue
            for name in names:
                root = name.partition(".")[0]
                assert root not in forbidden, (path.name, node.lineno, name)
                if root == "b3_cropper":
                    assert name == "b3_cropper.contracts", (path.name, node.lineno, name)


def test_tight_crop_trims_very_wide_cell(font):
    crop = text_cell("wide", "SN-2024-0101", font, size=(1100, 68))
    bgr = cv2.imdecode(np.frombuffer(crop.png_bytes, np.uint8), cv2.IMREAD_COLOR)
    line = tight_crop(bgr)
    assert line is not None
    assert line.shape[1] < bgr.shape[1] // 3


def test_reads_text_in_very_wide_cell(engine, font):
    crop = text_cell("wide", "SN-2024-0101", font, size=(1100, 68))
    assert engine.read_crops((crop,)) == {"wide": ("SN-2024-0101", "auto")}


def test_korean_english_parentheses_and_hyphen_recognition(engine, seven_cells):
    keys = {"maker", "device_name", "approval_no", "approval_date"}
    crops = tuple(c for c in seven_cells if c.field_key in keys)
    assert engine.read_crops(crops) == {key: (SAMPLES[key], "auto") for key in keys}


def test_only_and_exclude_filters_skip_inference_calls(stub_engine, seven_cells, monkeypatch):
    recognize = Mock(return_value=("X", 1.0))
    decode = Mock(wraps=cv2.imdecode)
    trim = Mock(wraps=tight_crop)
    monkeypatch.setattr(stub_engine, "_recognize_bgr", recognize)
    monkeypatch.setattr(cv2, "imdecode", decode)
    monkeypatch.setattr(engine_module, "tight_crop", trim)
    serial = {"serial_no"}
    for only, exclude, expected in (
        (serial, None, serial),
        (None, serial, SAMPLES.keys() - serial),
        ({"maker", "serial_no"}, serial, {"maker"}),
        (set(), None, set()),
    ):
        assert stub_engine.read_crops(seven_cells, only=only, exclude=exclude).keys() == expected
        for spy in (decode, trim, recognize):
            assert spy.call_count == len(expected)
            spy.reset_mock()


def test_blank_cell_and_dust_specks_return_needs_check_without_onnx(stub_engine, monkeypatch):
    recognize = Mock(side_effect=AssertionError("Unexpected ONNX inference on blank cell"))
    monkeypatch.setattr(stub_engine, "_recognize_bgr", recognize)
    image = Image.new("RGB", (400, 60), "white")
    blank = cell("blank", image)
    ImageDraw.Draw(image).point([(21, 10), (310, 43)], fill="black")
    dust = cell("dust", image)
    assert stub_engine.read_crops((blank, dust)) == {
        "blank": ("", "needs_check"), "dust": ("", "needs_check")
    }
    recognize.assert_not_called()


def test_tight_crop_preserves_original_pixels_and_ignores_border():
    image = Image.new("RGB", (80, 36), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 79, 35), outline="black", width=2)
    draw.rectangle((8, 12, 12, 19), fill=(80, 40, 20))
    draw.point((60, 15), fill="black")
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    np.testing.assert_array_equal(tight_crop(bgr), bgr[6:26, 2:19])


@pytest.mark.parametrize(("background", "ink", "box"), [
    (255, 235, (5, 4, 15, 15)),  # Low contrast.
    (0, 255, (5, 4, 15, 15)),    # Mostly black after inverse thresholding.
    (255, 0, (5, 4, 15, 6)),     # Ink spans only three rows.
])
def test_tight_crop_rejects_non_text(background, ink, box):
    image = Image.new("L", (40, 20), background)
    ImageDraw.Draw(image).rectangle(box, fill=ink)
    assert tight_crop(np.asarray(image.convert("RGB"))) is None


def test_model_path_from_environment(tmp_path, monkeypatch, session_factory):
    path = tmp_path / "custom.onnx"
    path.touch()
    monkeypatch.setenv("B3_OCR_MODEL_PATH", f"  {path}  ")
    OnnxLocalOCREngine()
    assert session_factory.call_args.args == (str(path),)


def test_explicit_model_path_overrides_environment(tmp_path, monkeypatch, session_factory):
    path = tmp_path / "explicit.onnx"
    path.touch()
    monkeypatch.setenv("B3_OCR_MODEL_PATH", str(tmp_path / "missing.onnx"))
    OnnxLocalOCREngine(path)
    assert session_factory.call_args.args == (str(path),)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_empty_environment_uses_packaged_model(tmp_path, monkeypatch, session_factory, value):
    monkeypatch.setattr(engine_module, "__file__", str(tmp_path / "engine.py"))
    if value is None:
        monkeypatch.delenv("B3_OCR_MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("B3_OCR_MODEL_PATH", value)
    path = tmp_path / "models" / DEFAULT_MODEL.name
    path.parent.mkdir()
    path.touch()
    OnnxLocalOCREngine()
    assert session_factory.call_args.args == (str(path),)


def test_missing_model_path_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "missing.onnx"
    monkeypatch.setenv("B3_OCR_MODEL_PATH", str(path))
    with pytest.raises(OCRError) as missing:
        OnnxLocalOCREngine()
    assert missing.value.code == "MODEL_NOT_FOUND"
    assert str(path) in str(missing.value)


def test_error_handling_missing_model_and_corrupt_bytes(tmp_path, stub_engine):
    with pytest.raises(OCRError) as missing:
        OnnxLocalOCREngine(tmp_path / "missing.onnx")
    assert missing.value.code == "MODEL_NOT_FOUND"
    for data in (b"", b"broken-bytes"):
        bad = LocalCrop("bad", data, (0.0, 0.0, 1.0, 1.0))
        with pytest.raises(OCRError) as corrupt:
            stub_engine.read_crops((bad,))
        assert corrupt.value.code == "INVALID_CROP_IMAGE"


def test_invalid_model_and_missing_dictionary(tmp_path, monkeypatch):
    path = tmp_path / "invalid.onnx"
    path.write_bytes(b"not an ONNX model")
    with pytest.raises(OCRError) as invalid:
        OnnxLocalOCREngine(path)
    assert invalid.value.code == "INVALID_MODEL"

    session = Mock()
    session.get_inputs.return_value = [Mock()]
    session.get_outputs.return_value = [Mock()]
    session.get_modelmeta.return_value.custom_metadata_map = {}
    monkeypatch.setattr(engine_module.ort, "InferenceSession", Mock(return_value=session))
    with pytest.raises(OCRError) as no_dictionary:
        OnnxLocalOCREngine(path)
    assert no_dictionary.value.code == "INVALID_MODEL"


@pytest.mark.parametrize("options", [
    {"intra_threads": 0}, {"min_confidence": -0.01},
    {"min_confidence": 1.01}, {"min_confidence": float("nan")},
])
def test_invalid_config(options):
    with pytest.raises(OCRError) as invalid:
        OnnxLocalOCREngine(**options)
    assert invalid.value.code == "INVALID_CONFIG"


@pytest.mark.parametrize(("text", "confidence", "status"), [
    ("", 1.0, "needs_check"), ("X", 0.84, "needs_check"), ("X", 0.85, "auto"),
])
def test_confidence_boundary(stub_engine, seven_cells, monkeypatch, text, confidence, status):
    monkeypatch.setattr(stub_engine, "_recognize_bgr", Mock(return_value=(text, confidence)))
    crop = seven_cells[0]
    assert stub_engine.read_crops((crop,)) == {crop.field_key: (text, status)}


def test_low_confidence_in_original_32px_cell(engine, font):
    text = "제IASM-2021-00호"
    crop = text_cell("sample", text, font)
    assert engine.read_crops((crop,)) == {"sample": (text, "needs_check")}


@pytest.mark.parametrize(("text", "prefix", "suffix", "mark", "calls"), [
    *((text, prefix, suffix, None, 2) for text, prefix, suffix in AFFIX_SAMPLES),
    ("제IAMS-2020-2호", "제", "호", (16, 18, 22, 20), 2),
    ("IAMS-2020-2", "제", "호", None, 1),
])
def test_strip_prefix_suffix_forced_alignment_and_absent_noop(
    engine, font, monkeypatch, text, prefix, suffix, mark, calls
):
    crop = text_cell("sample", text, font, prefix=prefix, suffix=suffix, mark=mark)
    if mark is not None:
        plain = replace(crop, strip_prefix="", strip_suffix="")
        first_text, _ = engine.read_crops((plain,))["sample"]
        assert first_text != text

    infer = Mock(wraps=engine._infer_ctc)
    monkeypatch.setattr(engine, "_infer_ctc", infer)
    assert engine.read_crops((crop,)) == {"sample": (text, "auto")}
    assert infer.call_count == calls
    if calls == 2:
        full_line, body = (call.args[0] for call in infer.call_args_list)
        assert body.shape[1] < full_line.shape[1]


@pytest.mark.parametrize(("prefix", "suffix", "expected", "calls"), [
    (" \t", " ", "IAMS-2020-2호", 1),
    ("🌱", " 호 ", "IAMS-2020-2 호 ", 2),
])
def test_whitespace_unknown_tokens_and_suffix_only(engine, font, monkeypatch,
                                                   prefix, suffix, expected, calls):
    crop = text_cell("sample", "IAMS-2020-2호", font, prefix=prefix, suffix=suffix)
    infer = Mock(wraps=engine._infer_ctc)
    monkeypatch.setattr(engine, "_infer_ctc", infer)
    result, _ = engine.read_crops((crop,))["sample"]
    assert result == expected
    assert infer.call_count == calls


def test_empty_second_read_falls_back_to_first_result(engine, font, monkeypatch):
    text, prefix, suffix = AFFIX_SAMPLES[0]
    crop = text_cell("sample", text, font, prefix=prefix, suffix=suffix)
    first = engine.read_crops((replace(crop, strip_prefix="", strip_suffix=""),))
    empty_body = Mock(return_value=("", 0.0))
    monkeypatch.setattr(engine, "_recognize_bgr", empty_body)
    assert engine.read_crops((crop,)) == first
    empty_body.assert_called_once()


@pytest.mark.parametrize(("tokens", "probs", "expected", "confidence", "status"), [
    ("ABCDEFGHIJ", [0.99] * 9 + [0.70], "ABCDEFGHIJ", 0.70, "needs_check"),
    ("Met One", [0.95] * 3 + [0.55] + [0.99] * 3, "Met One", 0.95, "auto"),
    (" ", [0.55], "", 0.0, "needs_check"),
])
def test_min_non_space_confidence_not_masked_by_mean_or_spaces(
    stub_engine, seven_cells, monkeypatch, tokens, probs, expected, confidence, status
):
    scores = np.zeros((1, len(tokens), len(stub_engine._characters)), dtype=np.float32)
    for t, (ch, prob) in enumerate(zip(tokens, probs)):
        scores[0, t, stub_engine._char_ids[ch]] = prob
        scores[0, t, 0] = 1 - prob
    monkeypatch.setattr(stub_engine._session, "run", Mock(return_value=[scores]))
    crop = seven_cells[0]
    image = cv2.imdecode(np.frombuffer(crop.png_bytes, np.uint8), cv2.IMREAD_COLOR)
    text, actual, *_ = stub_engine._infer_ctc(image)
    assert (text, actual) == (expected, pytest.approx(confidence))
    assert stub_engine.read_crops((crop,)) == {crop.field_key: (expected, status)}


def test_viterbi_repeated_token_requires_an_intervening_blank():
    scores = np.array([[0.01, 0.99], [0.01, 0.99], [1.0, 0.0], [0.01, 0.99]])
    assert engine_module._viterbi_end(scores[:2], [1, 1]) is None
    assert engine_module._viterbi_end(scores, [1, 1]) == 3


def test_suffix_seen_only_in_zero_padding_does_not_trigger_a_cut(stub_engine, font, monkeypatch):
    crop = text_cell("sample", "AB", font, suffix="X")
    scores = np.zeros((20, len(stub_engine._characters)), dtype=np.float32)
    scores[:, 0] = 1.0
    scores[-1, 0] = 0.0
    scores[-1, stub_engine._char_ids["X"]] = 1.0
    first = Mock(return_value=("AB", 0.91, scores, 320, 80))
    monkeypatch.setattr(stub_engine, "_infer_ctc", first)
    assert stub_engine.read_crops((crop,)) == {"sample": ("AB", "auto")}
    first.assert_called_once()


def test_two_thread_cpu_mode_and_speed(engine, seven_cells, font, monkeypatch):
    session = engine._session
    options = session.get_session_options()
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (2, 1)

    run = session.run
    inference_times = []

    def timed_run(*args, **kwargs):
        start = perf_counter()
        result = run(*args, **kwargs)
        inference_times.append(perf_counter() - start)
        return result

    monkeypatch.setattr(session, "run", timed_run)
    aligned_cells = tuple(text_cell(t, t, font, prefix=p, suffix=s) for t, p, s in AFFIX_SAMPLES)
    assert len(seven_cells) == 7
    for label, crops, expected, passes in (
        ("plain", seven_cells, SAMPLES, 1),
        ("aligned", aligned_cells, {t: t for t, _, _ in AFFIX_SAMPLES}, 2),
    ):
        inference_times.clear()
        start = perf_counter()
        result = engine.read_crops(crops)
        ms_per_cell = (perf_counter() - start) * 1000 / len(crops)
        assert result == {key: (value, "auto") for key, value in expected.items()}
        assert len(inference_times) == len(crops) * passes
        onnx_ms = sum(inference_times) * 1000 / len(crops)
        print(f"{label}, {len(crops)} cells, 2 CPU threads: {ms_per_cell:.2f} ms/cell "
              f"end-to-end, {onnx_ms:.2f} ms/cell ONNX")
        if label == "plain":
            assert ms_per_cell <= 80, ms_per_cell
