from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

from PIL import Image
import pytest

from b3_controller import ControllerError, ExamController
from b3_cropper import doc_cropper
from b3_cropper.contracts import B3Error, CropError, LocalCrop, PageCropBundle, SafeImage
from b3_device_db import SQLiteDeviceRepository
from b3_local_ocr import OnnxLocalOCREngine
from conftest import KEYS, SIZE
from test_controller_e2e import DEVICE, PAST, write_catalog, write_scan


@pytest.fixture
def opened_pages(monkeypatch):
    opened = []
    get_page = doc_cropper.pdfium.PdfDocument.get_page

    def track(document, index):
        opened.append(index)
        return get_page(document, index)

    monkeypatch.setattr(doc_cropper.pdfium.PdfDocument, "get_page", track)
    return opened


@pytest.fixture
def repo(tmp_path):
    with SQLiteDeviceRepository(tmp_path / "devices.sqlite") as database:
        yield database


def test_resume_empty_serial_real_pdf(tmp_path, repo, opened_pages):
    path = tmp_path / "multi.pdf"
    scan = write_scan(tmp_path / "scan.png", replace(DEVICE, serial_no=""))
    with Image.open(scan) as table:
        Image.new("RGB", SIZE, "white").save(path, save_all=True, append_images=[table],
                                             resolution=200, quality=98, subsampling=0)
    # Keep the empty serial cell clear of the printed divider after rasterization.
    config = doc_cropper._doc_preset(None)
    next(c for c in config["tables"]["top"]["crops"] if c.get("is_key"))["rel_box"][0] = .32
    config["preset_id"] = "inset"
    doc_cropper.save_preset(config, tmp_path)
    catalog = replace(DEVICE, model_code="BAM-1020∑")
    repo.import_approval_catalog(write_catalog(tmp_path / "catalog.xlsx", [catalog]))
    try:
        real_ocr = OnnxLocalOCREngine()
    except B3Error as exc:
        if exc.code == "MODEL_NOT_FOUND":
            pytest.skip("ONNX model is not bundled in git repository")
        raise
    ocr = Mock(wraps=real_ocr)
    cropper = Mock(wraps=doc_cropper)
    vision = Mock()
    vision.read_past_dates.return_value = [(day, "auto") for day in PAST]
    controller = ExamController(cropper=cropper, ocr=ocr, repo=repo, vision=vision, masker=Mock(), exporter=Mock())

    blank, empty = controller.ingest_pdf(path, "inset", user_dir=tmp_path)
    assert blank.warnings == ("TABLE_NOT_FOUND",)
    assert (empty.page_index, empty.status, empty.warnings) == (1, "needs_check", ("EMPTY_SERIAL",))
    assert opened_pages == [0, 1]
    assert vision.mock_calls == []
    ocr.reset_mock()
    opened_pages.clear()

    result = controller.ingest_page_with_serial(path, 1, " SN-NEW-2026 ", "inset", user_dir=tmp_path)
    assert opened_pages == [1]
    assert (result.page_index, result.serial_no, result.status, result.warnings) == (1, "SN-NEW-2026", "registered_new", ())
    ocr.read_crops.assert_called_once()
    assert ocr.read_crops.call_args.kwargs == {"exclude": {"serial_no"}}
    assert result.past_dates == tuple(PAST)
    assert result.field_crops == empty.field_crops
    assert result.field_statuses == dict.fromkeys((*KEYS, "past_dates"), "auto")
    cropper.inspect_crop_before_ai.assert_called_once_with(result.field_crops["past_dates"], kind="date_column")
    history, = vision.read_past_dates.call_args.args
    assert history.tag == "past_dates_p1" and vision.mock_calls == [call.read_past_dates(history)]
    assert repo.lookup_for_exam("SN-NEW-2026")[0] == result.record == replace(
        catalog, serial_no="SN-NEW-2026", first_exam_date=min(PAST), last_exam_date=max(PAST),
    )


@pytest.fixture
def bundle():
    local = tuple(LocalCrop(key, key.encode(), (0, 0, 1, 1)) for key in KEYS)
    serial = next(c for c in local if c.field_key == "serial_no")
    return PageCropBundle(1, serial, local, (SafeImage("past_dates_p1", b"dates", "digest"),))


def test_corrected_serial_with_multiple_catalog_candidates_returns_draft(repo, bundle, tmp_path):
    candidates = [replace(DEVICE, model_code=f"MODEL-X{i}", approval_no=f"제TEST-X{i}호") for i in (1, 2)]
    repo.import_approval_catalog(write_catalog(tmp_path / "series.xlsx", candidates))
    draft_device = replace(DEVICE, serial_no="SN-CORRECTED", model_code="MODEL-X", approval_no="")
    ocr, vision = Mock(), Mock()
    ocr.read_crops.return_value = {k: (getattr(draft_device, k), "auto") for k in KEYS if k != "serial_no"}
    vision.read_past_dates.return_value = [(day, "auto") for day in PAST]
    controller = ExamController(cropper=SimpleNamespace(crop_document=Mock(return_value=[bundle])),
                                ocr=ocr, repo=repo, vision=vision, masker=Mock(), exporter=Mock())

    draft = controller.ingest_page_with_serial("series.pdf", 1, draft_device.serial_no)
    assert (draft.status, draft.warnings) == ("needs_check", ("MULTIPLE_CATALOG_CANDIDATES",))
    assert draft.record == replace(draft_device, first_exam_date=min(PAST), last_exam_date=max(PAST))
    assert [entry.model_code for entry in draft.catalog_candidates] == [d.model_code for d in candidates]
    assert draft.field_crops == {**{k: k.encode() for k in KEYS}, "past_dates": b"dates"}
    assert draft.field_statuses == dict.fromkeys(draft.field_crops, "auto")
    assert draft.past_dates == tuple(PAST) and not repo.exists(draft.serial_no)


@pytest.mark.parametrize("status", ["needs_check", "failed"])
def test_uncertain_existing_confirm_correct_and_force(repo, bundle, status):
    existing = repo.register_device(replace(DEVICE, serial_no="SN-EXISTING", model_code="OLD"), [])
    crop = Mock(return_value=[bundle])
    ocr, vision = Mock(), Mock()
    controller = ExamController(cropper=SimpleNamespace(crop_document=crop), ocr=ocr, repo=repo,
                                vision=vision, masker=Mock(), exporter=Mock())
    ocr.read_crops.return_value = {"serial_no": (existing.serial_no, status)}
    result, = controller.ingest_pdf("scan.pdf")
    assert (result.status, result.record, result.warnings) == (
        "needs_check", existing, ("SERIAL_NEEDS_CHECK", "EXISTING_SERIAL_CANDIDATE"),
    )
    assert result.field_crops == {**{k: k.encode() for k in KEYS}, "past_dates": b"dates"}
    assert result.field_statuses == {**dict.fromkeys(result.field_crops, "needs_check"), "serial_no": status}
    ocr.read_crops.assert_called_once_with((bundle.serial_crop,), only={"serial_no"})
    assert vision.mock_calls == []
    ocr.reset_mock()

    confirmed = controller.ingest_page_with_serial("scan.pdf", 1, existing.serial_no)
    crop.assert_called_with("scan.pdf", None, user_dir=None, page_indices=(1,))
    assert (confirmed.status, confirmed.record) == ("skipped_existing", existing)
    assert confirmed.field_crops == {"serial_no": b"serial_no"}
    assert confirmed.field_statuses == {"serial_no": "auto"}
    assert ocr.mock_calls == vision.mock_calls == []

    ocr.read_crops.return_value = {k: (getattr(DEVICE, k), "auto") for k in KEYS if k != "serial_no"}
    vision.read_past_dates.return_value = [(day, "auto") for day in PAST]
    corrected = controller.ingest_page_with_serial("scan.pdf", 1, "SN-REAL-NEW")
    assert corrected.status == "registered_new"
    assert corrected.record == repo.lookup_for_exam("SN-REAL-NEW")[0]
    assert repo.lookup_for_exam(existing.serial_no)[0] == existing
    forced = controller.ingest_page_with_serial("scan.pdf", 1, existing.serial_no, force_read=True)
    assert forced.status == "registered_new"
    assert forced.record == repo.lookup_for_exam(existing.serial_no)[0] == replace(corrected.record, serial_no=existing.serial_no)
    assert forced.record.model_code == DEVICE.model_code and forced.past_dates == tuple(PAST)
    assert ocr.read_crops.call_args_list == [call(bundle.local_crops, exclude={"serial_no"})] * 2
    assert vision.mock_calls == [call.read_past_dates(bundle.ai_crops[0])] * 2


@pytest.mark.parametrize(("page", "serial", "code"), [
    (-1, "SN", "PAGE_OUT_OF_RANGE"), (True, "SN", "PAGE_OUT_OF_RANGE"),
    (0, "   ", "INVALID_SERIAL"), (0, None, "INVALID_SERIAL"),
])
def test_invalid_arguments_before_cropping(page, serial, code):
    cropper = Mock()
    controller = ExamController(cropper=cropper, repo=Mock(), ocr=Mock(), vision=Mock(), masker=Mock(), exporter=Mock())
    with pytest.raises(ControllerError) as error:
        controller.ingest_page_with_serial("unused.pdf", page, serial)
    assert error.value.code == code
    assert cropper.mock_calls == []


def test_missing_page_real_pdf(pdf_record, opened_pages):
    controller = ExamController(cropper=doc_cropper, repo=Mock(), ocr=Mock(), vision=Mock(), masker=Mock(), exporter=Mock())
    with pytest.raises(ControllerError) as error:
        controller.ingest_page_with_serial(pdf_record, 99, "SN")
    assert error.value.code == "PAGE_OUT_OF_RANGE" and opened_pages == []


@pytest.mark.parametrize("warning", ["TABLE_NOT_FOUND", "TABLE_LAYOUT_MISMATCH", "MISSING_SERIAL_CROP"])
def test_legacy_cropper_and_unreadable_table(bundle, warning):
    def legacy_crop(path, preset, *, user_dir):
        assert (path, preset, user_dir) == ("old.pdf", "form", Path("presets"))
        unreadable = (replace(bundle, serial_crop=None) if warning == "MISSING_SERIAL_CROP"
                      else replace(bundle, warnings=(warning,)))
        return [replace(bundle, page_index=0), unreadable]

    ocr, vision, repo = Mock(), Mock(), Mock()
    controller = ExamController(cropper=SimpleNamespace(crop_document=legacy_crop), repo=repo, ocr=ocr,
                                vision=vision, masker=Mock(), exporter=Mock())
    args = {"user_dir": Path("presets")}
    result = controller.ingest_page_with_serial("old.pdf", 1, " SN ", "form", **args)
    assert (result.page_index, result.serial_no, result.status, result.warnings) == (1, "SN", "needs_check", (warning,))
    assert result.field_statuses == dict.fromkeys((*KEYS, "past_dates"), "needs_check")
    assert result.field_crops["past_dates"] == b"dates"
    with pytest.raises(ControllerError) as error:
        controller.ingest_page_with_serial("old.pdf", 99, "SN", "form", **args)
    assert error.value.code == "PAGE_OUT_OF_RANGE"
    assert ocr.mock_calls == vision.mock_calls == repo.mock_calls == []


def test_select_pages_order_and_validation(pdf_record, opened_pages):
    expected = doc_cropper.crop_document(pdf_record)
    opened_pages.clear()
    assert doc_cropper.crop_document(pdf_path=pdf_record, page_indices=[2, 0, 2]) == [expected[2], expected[0]]
    assert opened_pages == [2, 0]
    opened_pages.clear()
    assert doc_cropper.crop_document(pdf_record, page_indices=[]) == []
    for invalid in (True, -1, 3, 1.0, "2"):
        with pytest.raises(CropError) as error:
            doc_cropper.crop_document(pdf_record, page_indices=[0, invalid])
        assert (error.value.code, error.value.message) == ("PAGE_OUT_OF_RANGE", f"Page index out of range: {invalid}")
    assert opened_pages == []


def test_image_page_selection(save_record, monkeypatch):
    path = save_record()
    assert doc_cropper.crop_document(input_path=path, preset_path=None) == doc_cropper.crop_document(path, page_indices=[0])
    decode = Mock(wraps=doc_cropper.cv2.imdecode)
    monkeypatch.setattr(doc_cropper.cv2, "imdecode", decode)
    assert doc_cropper.crop_document(path, page_indices=[]) == []
    for invalid in (True, 1, -1, 0.0):
        with pytest.raises(CropError) as error:
            doc_cropper.crop_document(path, page_indices=[0, invalid])
        assert (error.value.code, error.value.message) == ("PAGE_OUT_OF_RANGE", f"Page index out of range: {invalid}")
    decode.assert_not_called()
