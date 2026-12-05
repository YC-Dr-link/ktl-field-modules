"""Structural interfaces for the operations used by the exam controller."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from b3_cropper.contracts import (
    ApprovalCatalogEntry, ConvertMode, DeviceRecord, ExamTarget, ExportRow, LocalCrop, MaskedBatch,
    ModelSpec, PageCropBundle, PhotoValue, PreAICheckResult, SafeImage, ValueEdit, ValueStatus,
)


@runtime_checkable
class DocCropper(Protocol):
    def crop_document(
        self, input_path: str | Path, preset_path: str | Path | None = None,
        *, user_dir: str | Path | None = None,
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

    def update_serial(self, old_serial: str, new_serial: str) -> None: ...

    def list_model_specs(self) -> list[ModelSpec]: ...

    def upsert_model_spec(self, spec: ModelSpec) -> None: ...

    def record_exam(
        self, serial_no: str, exam_date: str, photo_first: str, values: list[str],
        sha256_by_name: dict[str, str], *, edits: Sequence[ValueEdit] = (),
    ) -> None: ...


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
