"""Types shared with callers. All boxes use (left, top, right, bottom)."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

CropRoute = Literal["local", "ai", "skip"]
ValueStatus = Literal["auto", "needs_check", "confirmed", "edited", "failed"]
ConvertMode = Literal["number", "x1000"]
DeviceCategory = Literal["sampling", "dust", "generic"]
SpecMode = Literal["enum_locked", "open_discovery"]
PreAICheckStatus = Literal["pass", "blank", "blocked"]
PanelMode = Literal["mono_lcd", "tft_inner_white"]
TextTopDirection = Literal["top", "right", "bottom", "left"]
RotationCW = Literal[0, 90, 180, 270]
DefectType = Literal["none", "ghost_or_faded", "blur_smear", "glare_or_cutoff"]
GateVerdictCode = Literal[
    "pass",
    "fail_ghost_or_faded",
    "fail_blur_smear",
    "fail_glare_or_cutoff",
    "fail_format",
    "unverified",
]
ReviewAction = Literal["pending", "auto_confirmed", "force_approved", "edited", "excluded"]
ReviewMode = Literal["manual", "ai_assisted"]
PhotoReviewStatusCode = Literal["unread", "reading", "needs_template", "failed", "needs_review", "ready", "excluded"]
ExportState = Literal["export_pending", "exported"]
Stage3EnginePreset = Literal["sol_medium", "gemini_flash_low"]

DIRECTION_TO_ROT_CW: dict[str, RotationCW] = {
    "top": 0,
    "right": 270,
    "bottom": 180,
    "left": 90,
}


class PhotoReviewStatus(TypedDict):
    photo_index: int
    status: PhotoReviewStatusCode
    field_keys: list[str]
    reason: str


@dataclass(frozen=True)
class LocalCrop:
    """Private PNG for local processing only."""

    field_key: str
    png_bytes: bytes
    rel_box: tuple[float, float, float, float]
    strip_prefix: str = ""
    strip_suffix: str = ""


@dataclass(frozen=True)
class SafeImage:
    tag: str
    clean_png_bytes: bytes
    source_sha256: str


@dataclass(frozen=True)
class PreAICheckResult:
    status: PreAICheckStatus
    reason: str = ""


@dataclass(frozen=True)
class PageCropBundle:
    page_index: int
    serial_crop: LocalCrop | None
    local_crops: tuple[LocalCrop, ...]
    ai_crops: tuple[SafeImage, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class MaskedBatch:
    inferred_exam_date: str
    photo_first: str
    screens: tuple[SafeImage, ...]
    sha256_by_name: dict[str, str]


@dataclass(frozen=True)
class ScreenRule:
    screen_type: str
    target_label: str
    convert: ConvertMode = "number"
    valid_range: tuple[float, float] | None = None
    expected_unit: str = ""


@dataclass(frozen=True)
class ModelSpec:
    model_code: str
    category: DeviceCategory
    screen_rules: tuple[ScreenRule, ...]

    @property
    def has_enum_rules(self) -> bool:
        return bool(self.screen_rules) and self.model_code != "GENERIC_DEFAULT"

    @property
    def allowed_screen_types(self) -> tuple[str, ...]:
        return tuple(r.screen_type for r in self.screen_rules) if self.has_enum_rules else ()


DEFAULT_GENERIC_SPEC = ModelSpec(
    model_code="GENERIC_DEFAULT",
    category="generic",
    screen_rules=(
        ScreenRule(screen_type="generic_main", target_label="화면 중앙 주 측정값", convert="number"),
    ),
)


@dataclass(frozen=True)
class ApprovalCatalogEntry:
    approval_no: str
    approval_date: str
    first_approval_date: str | None
    model_code: str
    device_name: str
    importer: str
    manufacturer: str
    inferred_category: DeviceCategory


@dataclass
class DeviceRecord:
    serial_no: str
    model_code: str
    device_name: str
    maker: str
    approval_no: str
    approval_date: str
    acquisition_date: str
    first_exam_date: str | None = None
    last_exam_date: str | None = None
    extra_fields: dict[str, str] | None = None
    edit_equipment_id: int | None = field(default=None, kw_only=True, compare=False, repr=False)
    edit_revision: int | None = field(default=None, kw_only=True, compare=False, repr=False)
    edit_origin: tuple[str, str | None, str | None] | None = field(default=None, kw_only=True, compare=False, repr=False)


@dataclass(frozen=True)
class IngestPageResult:
    page_index: int
    serial_no: str | None
    status: Literal["skipped_existing", "registered_new", "needs_check"]
    record: DeviceRecord | None = None
    catalog_candidates: tuple[ApprovalCatalogEntry, ...] = ()
    warnings: tuple[str, ...] = ()
    field_statuses: dict[str, ValueStatus] | None = None
    field_crops: dict[str, bytes] | None = None
    past_dates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Before catalog candidates were introduced, positional argument five held warnings.
        fifth = self.catalog_candidates
        if fifth and not self.warnings and all(isinstance(value, str) for value in fifth):
            object.__setattr__(self, "warnings", fifth)
            object.__setattr__(self, "catalog_candidates", ())


@dataclass(frozen=True)
class PhotoValue:
    photo_index: int
    raw_value: str
    convert: ConvertMode
    status: ValueStatus
    reason: str = ""
    matched_screen_type: str = ""
    observed_label: str = ""
    observed_unit: str = ""


@dataclass(frozen=True)
class ExamTarget:
    serial_no: str
    record: DeviceRecord | None
    spec: ModelSpec
    device_registered: bool
    spec_mode: SpecMode
    allowed_screen_types: tuple[str, ...]
    inferred_category: DeviceCategory = "generic"


@dataclass(frozen=True)
class ExamSessionReadResult:
    target: ExamTarget
    batch: MaskedBatch
    values: tuple[PhotoValue, ...]


@dataclass(frozen=True)
class ValueEdit:
    photo_index: int
    old_value: str
    new_value: str
    edited_at: str


@dataclass(frozen=True)
class ConfirmedPhotoExam:
    serial_no: str
    exam_date: str
    photo_first: str
    values: tuple[str, ...]
    sha256_by_name: dict[str, str]
    prev_exam_override: str | None
    edits: tuple[ValueEdit, ...]


@dataclass(frozen=True)
class ExportRow:
    photo_first: str
    serial_no: str
    record: DeviceRecord | None
    formatted_values: tuple[str, ...]
    prev_exam_override: str | None = None


@dataclass(frozen=True)
class TemplateFieldSpec:
    field_key: str
    label: str
    rel_box: tuple[float, float, float, float]
    format_regex: str = r"^[+-]?\d+(?:\.\d+)?$"
    convert: ConvertMode = "number"
    export_csv: bool = True
    export_order: int = 0
    caution_count: int = 0


@dataclass(frozen=True)
class TemplateSpec:
    template_key: str
    panel_mode: PanelMode = "mono_lcd"
    canon_w: int = 640
    canon_h: int = 400
    fields: tuple[TemplateFieldSpec, ...] = ()
    revision: int = 1
    ref_flat_png: bytes | None = None


@dataclass(frozen=True)
class Stage1Result:
    photo_index: int
    screen_type: str
    text_top_direction: TextTopDirection = "top"
    rot_cw: RotationCW = 0
    lcd_box_ltrb: tuple[float, float, float, float] | None = None
    raw_values: tuple[tuple[str, str], ...] = ()
    status: Literal["ok", "unknown", "discovery", "failed"] = "ok"
    error_reason: str = ""

    def values_dict(self) -> dict[str, str]:
        return dict(self.raw_values)


MAX_CHUNK_WIDTH = 4096


@dataclass(frozen=True)
class FieldChunk:
    chunk_id: str
    photo_index: int
    template_key: str
    template_revision: int
    field_key: str
    chunk_png_bytes: bytes
    source_sha256: str
    lcd_box_ltrb: tuple[float, float, float, float]
    rot_cw: RotationCW
    flat_source: str = "rect"
    diag_png_bytes: bytes | None = None
    blur_veto: bool = False
    midtone_anomaly_score: float = 0.0


@dataclass(frozen=True)
class TileSheetBundle:
    sheet_id: str
    sheet_png_bytes: bytes
    slot_to_chunk_id: tuple[tuple[str, str], ...]
    blur_veto_slots: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateVerdict:
    chunk_id: str
    decision: Literal["PASS", "FAIL"]
    defect_type: DefectType
    verdict_code: GateVerdictCode


@dataclass(frozen=True)
class ChunkReviewItem:
    photo_index: int
    template_key: str
    template_revision: int
    field_key: str
    source_sha256: str
    lcd_box_ltrb: tuple[float, float, float, float]
    rot_cw: RotationCW
    chunk_png_bytes: bytes
    diag_png_bytes: bytes = b""
    ai_raw_value: str = ""
    final_value: str = ""
    gate_verdict: GateVerdictCode = "unverified"
    status: Literal["auto", "needs_check", "resolved"] = "needs_check"
    review_action: ReviewAction = "pending"
    exclude_reason: str = ""
    convert: ConvertMode = "number"
    export_csv: bool = True
    export_order: int = 0
    priority_score: float = 0.0


@dataclass(frozen=True)
class LcdExamSummaryRow:
    exam_log_id: int
    session_uuid: str | None
    serial_no: str
    exam_date: str
    photo_first: str
    export_state: ExportState
    values: tuple[str, ...]


@dataclass(frozen=True)
class HumanCorrectionRecord:
    id: int
    chunk_reading_id: int
    wrong_value: str
    fixed_value: str
    gate_verdict: GateVerdictCode
    created_at: str


class B3Error(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class CropError(B3Error):
    """Document/photo cropping and preset validation error."""


def _read_preset(name: str, override: str | Path | None) -> dict:
    path = Path(override) if override is not None else Path(__file__).with_name("presets") / name
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CropError("INVALID_PRESET", f"Cannot read preset {path.name}") from exc
    if not isinstance(value, dict):
        raise CropError("INVALID_PRESET", "Expected a JSON object")
    return value


def _relative_box(value: object) -> tuple[float, float, float, float]:
    if isinstance(value, list) and len(value) == 4 and all(type(v) in (int, float) for v in value):
        x0, y0, x1, y1 = value
        if 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1:
            return float(x0), float(y0), float(x1), float(y1)
    raise CropError("INVALID_PRESET", "Expected a nonempty normalized box")
