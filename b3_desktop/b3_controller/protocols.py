"""Structural interfaces for the operations used by the exam controller."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from b3_cropper.contracts import (
    ApprovalCatalogEntry, ChunkReviewItem, ConfirmedPhotoExam, ConvertMode, DeviceRecord, ExamTarget, ExportRow,
    FieldChunk, GateVerdict, HumanCorrectionRecord, LcdExamSummaryRow, LocalCrop, MaskedBatch,
    ModelSpec, PageCropBundle, PanelMode, PhotoValue, PreAICheckResult, SafeImage, Stage1Result,
    TemplateSpec, TileSheetBundle, ValueEdit, ValueStatus,
)


class RecordPageCounter(Protocol):
    def record_page_count(self, source: str | Path) -> int: ...


class RecordImportIndex(Protocol):
    def record_candidates(self, serial: str) -> list[int]: ...
    def imported_record_page(self, file_sha: str, page_index: int) -> dict | None: ...

    def equipment_record_pages(self, equipment_id: int) -> list[dict]: ...

    def confirm_record_page(self, file_sha: str, page_index: int, record: DeviceRecord,
                            confirmed_dates: Sequence[str], *, equipment_id: int | None = None) -> dict: ...


class ReviewDatasetRepository(Protocol):
    def set_ocr_collection(self, enabled: bool) -> None: ...
    def ocr_collection_enabled(self) -> bool: ...
    def review_samples(self, visit_id: str, version: int) -> list[dict]: ...
    def review_sample(self, sample_id: int) -> dict: ...
    def review_capture_request(self, visit_id: str, request_key: str) -> tuple[bool, list | None]: ...


class InspectionVersionReader(Protocol):
    def inspection_version(self, visit_id: str, version: int | None = None) -> dict: ...

    def equipment_inspections(self, equipment_id: int) -> list[dict]: ...

    def previous_inspection(self, equipment_id: int, exam_date: str | None, *, exclude_visit: str = "",
                            exclude_b3_exam_log_id: int | None = None) -> dict: ...

    def save_inspection(self, equipment_id: int, visit_id: str, *, expected_version: int, request_key: str,
                        state: str, exam_date: str | None, photos: Sequence[str], record_pages: Sequence[int],
                        results: dict) -> dict: ...


@runtime_checkable
class DocCropper(Protocol):
    def crop_document(
        self, pdf_path: str | Path, preset: str | Path | None = None,
        *, user_dir: str | Path | None = None, page_indices: Sequence[int] | None = None,
    ) -> list[PageCropBundle]: ...

    def inspect_crop_before_ai(
        self, png_bytes: bytes, *, kind: Literal["date_column", "field"] = "field",
    ) -> PreAICheckResult: ...

    def detect_cells_for_editor(
        self, source: str | Path, *, page_index: int = 0, preset_path: str | Path | None = None,
        h_bar_ratio: float | None = None, v_bar_ratio: float | None = None,
    ) -> dict[str, list[tuple[float, float, float, float]]]: ...

    def list_presets(self, user_dir: str | Path | None = None) -> list[str]: ...

    def save_preset(self, preset_data: dict, user_dir: str | Path) -> Path: ...

    def delete_preset(self, preset_id: str, user_dir: str | Path) -> None: ...


@runtime_checkable
class LocalOCREngine(Protocol):
    def read_crops(
        self, crops: tuple[LocalCrop, ...], *, only: set[str] | None = None,
        exclude: set[str] | None = None,
    ) -> dict[str, tuple[str, ValueStatus]]: ...


@runtime_checkable
class DeviceRepository(Protocol):
    def exists(self, serial_no: str) -> bool: ...

    def lookup_for_exam(self, serial_no: str) -> tuple[DeviceRecord | None, ModelSpec]: ...

    def find_model_spec(self, model_code: str) -> ModelSpec | None: ...

    def has_model_spec(self, model_code: str) -> bool: ...

    def resolve_exam_target(self, serial_no: str, *, model_code_hint: str = "") -> ExamTarget: ...

    def import_approval_catalog(self, path: str | Path, *, source_version: str = "") -> int: ...

    def get_catalog_version(self) -> str | None: ...

    def match_approval_catalog(
        self, approval_no: str, approval_date: str, model_code: str, maker: str = "",
    ) -> list[ApprovalCatalogEntry]: ...

    def register_device(self, record: DeviceRecord, past_dates: list[str]) -> DeviceRecord: ...

    def search(self, query: str) -> list[DeviceRecord]: ...

    def update_serial(self, old_serial: str, new_serial: str, *, equipment_id: int | None = None,
                      expected_revision: int | None = None) -> None: ...

    def equipment_detail(self, equipment_id: int) -> dict: ...

    def find_equipment(self, sticker: str) -> dict | None: ...

    def search_equipment(self, query: str = "") -> list[dict]: ...

    def create_equipment(self, sticker: str | None = None, *, model: str = "", name: str = "") -> dict: ...

    def set_equipment_sticker(self, equipment_id: int, sticker: str, *, expected: str | None,
                              expected_revision: int) -> dict: ...

    def link_b3_equipment(self, equipment_id: int, b3_equipment_id: int, *, expected_serial: str,
                          expected_sticker: str | None, expected_revision: int, expected_b3_revision: int) -> dict: ...

    def list_model_specs(self) -> list[ModelSpec]: ...

    def upsert_model_spec(self, spec: ModelSpec) -> None: ...

    def record_exam(
        self, serial_no: str, exam_date: str, photo_first: str, values: list[str],
        sha256_by_name: dict[str, str], *, edits: Sequence[ValueEdit] = (),
    ) -> None: ...

    def export_photo_batch(
        self, exams: Sequence[ConfirmedPhotoExam], publish: Callable[[list[DeviceRecord | None]], Path],
        *, retry_key: str | None = None,
    ) -> Path: ...


@runtime_checkable
class PhotoMasker(Protocol):
    def mask_photos(
        self, paths: Sequence[str | Path], preset_path: str | Path | None = None,
    ) -> MaskedBatch: ...


@runtime_checkable
class VisionAIClient(Protocol):
    def read_past_dates(self, date_col: SafeImage) -> list[tuple[str, ValueStatus]]: ...

    def read_field_crop(self, crop: SafeImage, field_key: str) -> tuple[str, ValueStatus]: ...

    def read_screens(self, screens: tuple[SafeImage, ...], spec: ModelSpec) -> list[PhotoValue]: ...


@runtime_checkable
class Exporter(Protocol):
    def format_value(self, raw_value: str, convert: ConvertMode) -> str: ...

    def export(
        self, rows: list[ExportRow], out_path: str | Path, *,
        fmt: Literal["csv", "txt"] = "csv", encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig",
    ) -> Path: ...


@runtime_checkable
class Stage1Extractor(Protocol):
    def extract_photos(
        self, photos: Sequence[SafeImage], templates: Sequence[TemplateSpec] = (),
    ) -> list[Stage1Result]: ...


@runtime_checkable
class Stage2CpuProcessor(Protocol):
    def extract_lcd_panel(
        self, photo: SafeImage, stage1: Stage1Result, *, panel_mode: PanelMode = "mono_lcd",
        canon_wh: tuple[int, int] | None = None,
    ) -> tuple[bytes, str]: ...

    def slice_chunks(
        self, photo: SafeImage, stage1: Stage1Result, template: TemplateSpec,
    ) -> tuple[FieldChunk, ...]: ...


@runtime_checkable
class TileRenderer(Protocol):
    def compose_e1_tile_sheets(
        self, chunks: Sequence[FieldChunk], *, max_slots_per_sheet: int = 9, cols: int = 3,
    ) -> tuple[TileSheetBundle, ...]: ...

    def render_color_svd_diag_png(self, chunk_png_bytes: bytes) -> bytes: ...


@runtime_checkable
class Stage3QualityGate(Protocol):
    def evaluate_sheets(self, sheets: Sequence[TileSheetBundle]) -> dict[str, GateVerdict]: ...


class LcdDraftDeletion(Protocol):
    def delete_lcd_draft(self, session_uuid: str) -> bool: ...


@runtime_checkable
class LcdDeviceRepository(DeviceRepository, Protocol):
    def save_lcd_draft(
        self, serial_no: str, session_uuid: str, expected_version: int, payload: str,
        blobs: dict[str, bytes],
    ) -> int: ...

    def load_lcd_draft(
        self, serial_no: str, session_uuid: str,
    ) -> tuple[int, str, dict[str, bytes]] | None: ...

    def list_lcd_drafts(self, serial_no: str = "") -> list[dict[str, object]]: ...

    def get_by_serial(self, serial_no: str) -> DeviceRecord | None: ...

    def get_lcd_exam_photo_first(self, exam_log_id: int) -> str: ...

    def get_pending_lcd_exam_snapshot(
        self, serial_no: str, session_uuid: str, *, export_last_exam_date_override: str | None = None,
    ) -> tuple[int, DeviceRecord, str, list[str], dict[str, str], list[str]] | None: ...

    def get_device_id(self, serial_no: str) -> int | None: ...

    def ensure_device(self, serial_no: str, *, default_model_code: str = "UNREGISTERED") -> DeviceRecord: ...

    def list_serial_templates(self, serial_no: str) -> list[TemplateSpec]: ...

    def upsert_serial_template(
        self, serial_no: str, template: TemplateSpec, *, bump_revision_on_change: bool = True,
        expected_template: TemplateSpec | None = None, expect_new: bool = False,
    ) -> TemplateSpec: ...

    def delete_serial_template(self, serial_no: str, template_key: str, *,
                               expected_template: TemplateSpec | None = None, expect_absent: bool = False) -> None: ...

    def finalize_lcd_exam(
        self, *, session_uuid: str, serial_no: str, exam_date: str, photo_first: str,
        formatted_values: Sequence[str], sha256_by_name: dict[str, str], chunks: Sequence[ChunkReviewItem],
        ensure_unregistered: bool = True, expected_device_id: int | None = None,
        export_last_exam_date_override: str | None = None, draft_version: int | None = None,
        review_mode: Literal["manual", "ai_assisted"] | None = None,
        excluded_photos: dict[int, str] | None = None,
        expected_templates: Sequence[TemplateSpec] | None = None,
        superseded_reviews: Sequence[ChunkReviewItem] = (),
    ) -> tuple[int, str | None, DeviceRecord]: ...

    def mark_exam_exported(self, exam_log_id: int) -> None: ...

    def list_superseded_reviews(self, exam_log_id: int) -> list[dict[str, object]]: ...

    def get_superseded_crop(self, history_id: int) -> bytes | None: ...

    def list_lcd_exam_summaries(self, serial_no: str = "") -> list[LcdExamSummaryRow]: ...

    def list_exam_chunks_metadata(self, exam_log_id: int) -> list[dict[str, object]]: ...

    def get_chunk_png(self, chunk_reading_id: int) -> bytes: ...

    def list_human_corrections(self, serial_no: str = "") -> list[HumanCorrectionRecord]: ...
