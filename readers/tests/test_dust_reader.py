import json
from pathlib import Path

import pytest
from ktl_contract import ReadError
from ktl_contract.testing import check_reader, check_reader_rejects

from ktl_readers import dust
from ktl_readers import get_reader

SYNTHETIC = Path(__file__).resolve().parents[1] / "synthetic" / "dust"


def box(text, x, y, w=120, h=30, score=0.99):
    return dust._Box(text, score, x, y, x + w, y + h)


def screen(screen_id):
    return next(s for s in dust._SCREENS if s.id == screen_id)


# ---- 화면 판별 · 라벨 옆 값 고르기 (OCR 없이) ----

def test_classify_by_screen_title():
    assert dust._classify([box("CALIBRATION MODE", 0, 0)]).id == "bam_calibration"
    assert dust._classify([box("Calibrate Setup", 0, 0)]).id == "bam_setup"
    assert dust._classify([box("Data Recall", 0, 0)]).id == "bam_recall"
    assert dust._classify([box("Running", 0, 0)]).kind == "measuring"
    assert dust._classify([box("648185", 0, 0), box("24.4", 0, 50)]) is None


def test_label_value_on_same_row_beats_bigger_counts():
    boxes = [box("CALIBRATION MODE", 0, 0), box("CAL MASS", 0, 60), box("0.823", 200, 55, h=40),
             box("Io", 0, 140), box("648185", 200, 135, h=40), box("I", 0, 220), box("486132", 200, 215, h=40)]
    pick = dust._pick(boxes, screen("bam_calibration"))
    assert (pick.value, pick.warnings) == ("0.823", [])
    assert pick.confidence > 0.8


def test_label_value_inline_and_below():
    inline = dust._pick([box("Conc -0.003 mg/m3", 0, 0)], screen("bam_recall"))
    assert inline.value == "-0.003"
    below = dust._pick([box("mg/cm2", 0, 0), box("0.865", 0, 40, h=50), box("COUNT 12345", 200, 160)],
                       screen("mezus_span"))
    assert below.value == "0.865"


def test_no_label_means_no_pick():
    boxes = [box("CALIBRATE SETUP", 0, 0), box("Cv", 0, 60), box("1.004", 200, 60)]
    assert dust._pick(boxes, screen("bam_setup")) is None


@pytest.mark.parametrize(
    ("value", "code"),
    [("648185", "FORMAT_CHECK_FAILED"), ("2.", "FORMAT_CHECK_FAILED"), ("0.000", "PRE_MEASURE_SCREEN"),
     ("1.904", "FORMAT_CHECK_FAILED"), ("0.86", "FORMAT_CHECK_FAILED")],
)
def test_suspicious_values_get_low_confidence_and_warning(value, code):
    pick = dust._pick([box("ABS", 0, 0, w=50), box(value, 80, 0)], screen("bam_setup"))
    assert pick.value == value
    assert pick.confidence <= 0.5
    assert pick.warnings[0].code == code


def test_two_labels_with_different_values_need_check():
    boxes = [box("CAL MASS", 0, 0), box("0.823", 200, 0), box("CAL MASS", 0, 300), box("0.851", 200, 300)]
    pick = dust._pick(boxes, screen("bam_calibration"))
    assert pick.confidence <= 0.5
    assert any(w.code == "MULTIPLE_CANDIDATES" for w in pick.warnings)


# ---- Reader 전체 (사진 열기에 OpenCV 필요) ----

@pytest.fixture
def fake_photo(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from ktl_readers import preprocess

    shape = {"value": (1200, 1600, 3)}
    monkeypatch.setattr(preprocess, "load_image", lambda _path: np.zeros(shape["value"], np.uint8))
    monkeypatch.setattr(dust.DustReader, "__init__", lambda self: None)
    monkeypatch.setattr(dust, "_read_crop", lambda *_args: None)

    def use(boxes, size=(1200, 1600, 3)):
        shape["value"] = size
        calls = []
        monkeypatch.setattr(dust, "_ocr_boxes", lambda _image: calls.append(1) or boxes)
        return dust.DustReader(), calls

    return use


def test_reader_reads_labelled_value_with_bbox(fake_photo):
    reader, _ = fake_photo([box("Data Recall", 0, 0), box("Conc", 10, 60, w=60), box("-0.004", 100, 60),
                            box("AT", 10, 120, w=30), box("24.4", 100, 120)])
    result = reader.read("unused.jpg", "blank_1")
    value = result.values[0]
    assert (value.key, value.value, value.label, value.unit) == ("value", "-0.004", "공시험 1", "mg/m³")
    assert value.bbox == [100, 60, 220, 90]
    assert value.confidence > 0.8 and not result.warnings
    check_reader(reader, "unused.jpg", "blank_1")


@pytest.mark.parametrize(
    ("boxes", "code"),
    [([box("648185", 0, 0), box("24.4", 0, 60)], "UNKNOWN_SCREEN"),
     ([box("Running", 0, 0), box("2.", 0, 60)], "PRE_MEASURE_SCREEN"),
     ([box("표보기", 0, 0), box("0.812", 0, 60)], "MULTI_VALUE_SCREEN"),
     ([box("CALIBRATION MODE", 0, 0), box("Io", 0, 60), box("648185", 100, 60)], "LABEL_NOT_FOUND")],
)
def test_reader_leaves_blank_with_warning(fake_photo, boxes, code):
    reader, _ = fake_photo(boxes)
    result = reader.read("unused.jpg", "span_1")
    assert result.values == []
    assert [w.code for w in result.warnings] == [code]


def test_small_photo_is_blank_without_ocr(fake_photo):
    reader, calls = fake_photo([box("ABS", 0, 0), box("0.865", 80, 0)], size=(384, 500, 3))
    result = reader.read("unused.jpg", "span_film")
    assert result.values == [] and result.warnings[0].code == "IMAGE_TOO_SMALL"
    assert calls == []


def test_item_and_screen_mismatch_lowers_confidence(fake_photo):
    reader, _ = fake_photo([box("CALIBRATE SETUP", 0, 0), box("ABS", 0, 60, w=50), box("0.865", 80, 60)])
    result = reader.read("unused.jpg", "blank_2")
    assert result.values[0].confidence <= 0.5
    assert result.warnings[0].code == "ITEM_SCREEN_MISMATCH"


def test_crop_reading_that_disagrees_is_flagged(fake_photo, monkeypatch):
    reader, _ = fake_photo([box("CALIBRATE SETUP", 0, 0), box("ABS", 0, 60, w=50), box("0.86", 80, 60)])
    crop_pick = dust._Pick("0.865", 0.97, box("0.865", 0, 0))
    monkeypatch.setattr(dust, "_read_crop", lambda *_args: (crop_pick, [80, 60, 200, 90]))
    result = reader.read("unused.jpg", "span_film")
    assert result.values[0].value == "0.865"
    assert result.values[0].confidence <= 0.5
    assert any(w.code == "OCR_VARIANTS_DISAGREE" for w in result.warnings)


def test_unreadable_file_raises_read_error(tmp_path):
    pytest.importorskip("cv2")
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    reader = dust.DustReader.__new__(dust.DustReader)
    check_reader_rejects(reader, str(bad), "span_1")


# ---- 합성 정답셋 ----

def test_dust_synthetic_dataset_has_two_models_and_answers():
    images = sorted(SYNTHETIC.glob("*.jpg"))
    assert len(images) >= 30
    models = set()
    for image_path in images:
        truth = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))
        assert truth["reader"] == "dust"
        assert set(truth["values"]) <= {"value"}
        assert truth["values"] or truth["warnings"], "빈칸 정답에는 기대 경고가 있어야 함"
        models.add(truth["model"])
        assert image_path.read_bytes().startswith(b"\xff\xd8")
    assert models == {"bam1020", "mezus610"}


def test_synthetic_accuracy_without_confident_wrong_values():
    pytest.importorskip("rapidocr")
    from ktl_readers.accuracy import MIN_FIELD_ACCURACY, evaluate

    metrics = evaluate()
    assert metrics.confident_wrong == []
    assert metrics.too_slow == []
    assert metrics.accuracy >= MIN_FIELD_ACCURACY


def test_registered_reader_is_dust():
    assert get_reader("dust", fake_fallback=False).name == "dust"
    with pytest.raises(KeyError):
        get_reader("nope", fake_fallback=False)
