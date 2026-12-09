import hashlib
import re
from contextlib import contextmanager
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from b3_cropper.contracts import (
    ApprovalCatalogEntry, B3Error, ConfirmedPhotoExam, ConvertMode, CropError, DeviceRecord, ExamSessionReadResult, ExamTarget,
    ExportRow, IngestPageResult, LocalCrop, MaskedBatch, ModelSpec, PageCropBundle, PhotoValue, PreAICheckResult,
    ReviewMode, SafeImage, TemplateSpec, TileSheetBundle, ValueEdit, ValueStatus, _read_preset,
)

from .api_keys import ApiKeyProvider, has_api_key, save_api_key
from .review_samples import export_review_samples, save_selected_fields
from .protocols import (
    InspectionVersionReader, RecordImportIndex, RecordPageCounter, ReviewDatasetRepository,
    DeviceRepository, DocCropper, Exporter, LcdDeviceRepository, LcdDraftDeletion, LocalOCREngine, PhotoMasker,
    Stage1Extractor, Stage2CpuProcessor, Stage3QualityGate, TileRenderer, VisionAIClient,
)

if TYPE_CHECKING:
    from .lcd_session import LcdExamSession

NoticeFetcher = Callable[[str, float], str]
ExamSession: TypeAlias = tuple[
    str, str, MaskedBatch, Sequence[tuple[str, ConvertMode] | PhotoValue], str | None, Sequence[ValueEdit],
]
_CATALOG_FIELDS = {"maker", "device_name", "model_code", "approval_no", "approval_date"}
_INVALID_PAGE_MESSAGE = "유효한 페이지 번호를 입력해 주세요."
_NOTICE = re.compile(r"제\s*(20\d{2})-(\d+)호|(?<!\d)(20\d{2})\.\s*(\d{1,2})(?!\d)")
_EXAM_DATE = re.compile(r"(\d{4})\s*([./-])\s*(\d{1,2})\s*\2\s*(\d{1,2})")


class ControllerError(B3Error):
    """An exam cannot be finalized with the supplied inputs."""


@contextmanager
def _record_snapshot(source):
    """Hash and render the same local bytes even if incoming scans are replaced during review."""
    with TemporaryDirectory(prefix="b3-record-") as directory:
        path = Path(directory) / ("document" + Path(source).suffix)
        copyfile(source, path)
        with path.open("rb") as stream:
            yield path, hashlib.file_digest(stream, "sha256").hexdigest()


def _utf8_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _apply_catalog(record: DeviceRecord, entry: ApprovalCatalogEntry) -> DeviceRecord:
    maker = "".join(record.maker.casefold().split())
    manufacturer = "".join(entry.manufacturer.casefold().split())
    matches = maker and manufacturer and (maker in manufacturer or manufacturer in maker)
    return replace(
        record, approval_no=entry.approval_no,
        approval_date=_normalized_day(entry.approval_date) or entry.approval_date,
        device_name=entry.device_name, model_code=entry.model_code,
        maker=entry.manufacturer if matches else entry.importer or record.maker,
    )


@dataclass(frozen=True)
class _Notice:
    family: Literal["month", "issue"]
    version: tuple[int, int]
    token: str


def _latest_notice(text: str) -> _Notice | None:
    latest = None
    for match in _NOTICE.finditer(text):
        notice_year, issue, month_year, month = match.groups()
        if month is not None:
            if not 1 <= int(month) <= 12:
                continue
            notice = _Notice("month", (int(month_year), int(month)), f"{month_year}.{int(month):02}")
        else:
            notice = _Notice("issue", (int(notice_year), int(issue)), f"제{notice_year}-{issue}호")
        # Issue numbers and calendar months have independent sequences. For the
        # same year use the first published token's family when both are present.
        if latest is None or notice.version[0] > latest.version[0] or (
            notice.family == latest.family and notice.version > latest.version
        ):
            latest = notice
    return latest


def _normalized_day(value: str) -> str | None:
    text = value.strip() if isinstance(value, str) else ""
    if "." in text[:-1]:
        text = text.removesuffix(".")
    match = _EXAM_DATE.fullmatch(text)
    if match:
        try:
            return date(*map(int, match.group(1, 3, 4))).isoformat()
        except ValueError:
            pass
    return None


def _field_crops(bundle: PageCropBundle) -> dict[str, bytes]:
    crops = {crop.field_key: crop.png_bytes for crop in bundle.local_crops}
    if bundle.serial_crop is not None:
        crops[bundle.serial_crop.field_key] = bundle.serial_crop.png_bytes
    crops.update({re.sub(r"_p\d+$", "", crop.tag): crop.clean_png_bytes for crop in bundle.ai_crops})
    return crops


def _page_for_review(
    bundle: PageCropBundle, serial: str | None, warnings: tuple[str, ...],
    record: DeviceRecord | None = None, serial_status: ValueStatus = "needs_check",
) -> IngestPageResult:
    crops = _field_crops(bundle)
    statuses: dict[str, ValueStatus] = dict.fromkeys(crops, "needs_check")
    if bundle.serial_crop is not None and serial_status == "failed":
        statuses[bundle.serial_crop.field_key] = "failed"
    return IngestPageResult(bundle.page_index, serial, "needs_check", record, warnings=warnings,
                            field_crops=crops, field_statuses=statuses)


class ExamController:
    def __init__(
        self, *, cropper: DocCropper, ocr: LocalOCREngine, repo: DeviceRepository,
        masker: PhotoMasker, vision: VisionAIClient, exporter: Exporter,
        notice_fetcher: NoticeFetcher | None = None,
        stage1: Stage1Extractor | None = None, stage2: Stage2CpuProcessor | None = None,
        stage3: Stage3QualityGate | None = None,
        compose_sheets: Callable[..., tuple[TileSheetBundle, ...]] | None = None,
        render_diag_png: Callable[[bytes], bytes] | None = None,
        tile_renderer: TileRenderer | None = None,
        review_capture: Callable[[str, str, str], dict] | None = None,
        review_reader_version: str | None = None,
        stage2_cpu: Stage2CpuProcessor | None = None, user_preset_dir: str | Path | None = None,
    ) -> None:
        self._cropper = cropper
        self._ocr = ocr
        self._repo = repo
        self._masker = masker
        self._vision = vision
        self._exporter = exporter
        self._notice_fetcher = notice_fetcher
        self._stage1 = stage1
        if stage2_cpu is not None and stage2 is not None and stage2_cpu is not stage2:
            raise ValueError("Supply one Stage 2 CPU processor.")
        self._stage2 = stage2 if stage2_cpu is None else stage2_cpu
        self._user_preset_dir = user_preset_dir
        self._stage3 = stage3
        if tile_renderer is None and isinstance(self._stage2, TileRenderer):
            tile_renderer = self._stage2
        if tile_renderer is not None:
            if compose_sheets is None:
                compose_sheets = tile_renderer.compose_e1_tile_sheets
            if render_diag_png is None:
                render_diag_png = tile_renderer.render_color_svd_diag_png
        self._compose_sheets = compose_sheets
        self._render_diag_png = render_diag_png
        self._review_capture = review_capture
        self._review_reader_version = review_reader_version
        self._review_png_size = getattr(tile_renderer, "png_size", None)
        self._review_verify_field = getattr(tile_renderer, "verify_panel_field", None)

    def list_serial_templates(self, serial_no: str) -> list[TemplateSpec]:
        return cast(LcdDeviceRepository, self._repo).list_serial_templates(serial_no)

    def save_api_key(self, provider: ApiKeyProvider, api_key: str) -> None:
        """Register or replace a Gemini or OpenAI key for this Windows user."""
        save_api_key(provider, api_key)

    def has_api_key(self, provider: ApiKeyProvider) -> bool:
        return has_api_key(provider)

    def list_lcd_exam_summaries(self, serial_no: str | None = None) -> list[dict[str, object]]:
        return [asdict(row) for row in cast(LcdDeviceRepository, self._repo).list_lcd_exam_summaries(serial_no or "")]

    def list_lcd_drafts(self, serial_no: str = "") -> list[dict[str, object]]:
        """List recoverable inspections independently of finalized exam history."""
        return cast(LcdDeviceRepository, self._repo).list_lcd_drafts(serial_no)

    def delete_lcd_draft(self, session_uuid: str) -> bool:
        return cast(LcdDraftDeletion, self._repo).delete_lcd_draft(session_uuid)

    def list_superseded_reviews(self, exam_log_id: int) -> list[dict[str, object]]:
        return cast(LcdDeviceRepository, self._repo).list_superseded_reviews(exam_log_id)

    def get_superseded_crop(self, history_id: int) -> bytes | None:
        return cast(LcdDeviceRepository, self._repo).get_superseded_crop(history_id)

    def list_exam_chunks_metadata(self, exam_log_id: int) -> list[dict[str, object]]:
        return cast(LcdDeviceRepository, self._repo).list_exam_chunks_metadata(exam_log_id)

    def get_chunk_png(self, chunk_reading_id: int) -> bytes | None:
        try:
            return cast(LcdDeviceRepository, self._repo).get_chunk_png(chunk_reading_id)
        except B3Error as exc:
            if exc.code == "CHUNK_NOT_FOUND":
                return None
            raise

    def list_human_corrections(self, serial_no: str | None = None) -> list[dict[str, object]]:
        return [asdict(row) for row in cast(LcdDeviceRepository, self._repo).list_human_corrections(serial_no or "")]

    def get_catalog_version(self) -> str | None:
        return self._repo.get_catalog_version()

    def save_serial_template(self, serial_no: str, template: TemplateSpec) -> TemplateSpec:
        return cast(LcdDeviceRepository, self._repo).upsert_serial_template(serial_no, template)

    def delete_serial_template(self, serial_no: str, template_key: str) -> None:
        cast(LcdDeviceRepository, self._repo).delete_serial_template(serial_no, template_key)

    def open_lcd_session(
        self, serial_no: str, photo_paths: Sequence[str | Path], *,
        mask_preset_path: str | Path | None = None, session_uuid: str | None = None, auto_run: bool = True,
        review_mode: ReviewMode = "manual",
    ) -> "LcdExamSession":
        from .lcd_session import LcdExamSession

        if (self._stage1 is None or self._stage2 is None or self._stage3 is None
                or self._compose_sheets is None or self._render_diag_png is None):
            raise ControllerError("MISSING_LCD_COMPONENTS", "LCD 판독 단계와 타일 렌더러를 설정해 주세요.")
        session = LcdExamSession(
            serial_no, photo_paths, masker=self._masker, mask_preset_path=mask_preset_path,
            session_uuid=session_uuid, repo=cast(LcdDeviceRepository, self._repo), exporter=self._exporter,
            stage1=self._stage1, stage2=self._stage2, stage3=self._stage3,
            compose_sheets=self._compose_sheets, render_diag_png=self._render_diag_png,
            resume_without_photos=not auto_run, review_mode=review_mode,
        )
        restored = session._open_draft()
        if auto_run and not restored:
            session.run_pipeline()
        return session

    def ingest_pdf(
        self, pdf_path: str | Path, preset: str | Path | None = None,
        *, user_dir: str | Path | None = None,
    ) -> list[IngestPageResult]:
        effective_user_dir = self._user_preset_dir if user_dir is None else user_dir
        bundles = self._cropper.crop_document(pdf_path, preset, user_dir=effective_user_dir)
        return [self._ingest_page(bundle) for bundle in bundles]

    def ingest_page_with_serial(
        self, pdf_path: str | Path, page_index: int, serial_no: str,
        preset: str | Path | None = None, *, user_dir: str | Path | None = None,
        force_read: bool = False,
    ) -> IngestPageResult:
        """Resume one zero-based page using the serial confirmed by the operator."""
        if type(page_index) is not int or page_index < 0:
            raise ControllerError("PAGE_OUT_OF_RANGE", _INVALID_PAGE_MESSAGE)
        if not _utf8_text(serial_no) or not serial_no.strip():
            raise ControllerError("INVALID_SERIAL", "유효한 기기 일련번호를 입력해 주세요.")
        clean_serial = serial_no.strip()
        effective_user_dir = self._user_preset_dir if user_dir is None else user_dir
        crop = self._cropper.crop_document
        try:
            bundles = crop(pdf_path, preset, user_dir=effective_user_dir, page_indices=(page_index,))
        except TypeError as exc:
            if "unexpected keyword argument 'page_indices'" not in str(exc):
                raise
            bundles = crop(pdf_path, preset, user_dir=effective_user_dir)
        except CropError as exc:
            if exc.code == "PAGE_OUT_OF_RANGE":
                raise ControllerError(exc.code, _INVALID_PAGE_MESSAGE) from exc
            raise
        bundle = next((item for item in bundles if item.page_index == page_index), None)
        if bundle is None:
            raise ControllerError("PAGE_OUT_OF_RANGE", _INVALID_PAGE_MESSAGE)
        key_crop = bundle.serial_crop
        if key_crop is None or {"TABLE_NOT_FOUND", "TABLE_LAYOUT_MISMATCH"}.intersection(bundle.warnings):
            return _page_for_review(bundle, clean_serial, bundle.warnings or ("MISSING_SERIAL_CROP",))
        if not force_read and self._repo.exists(clean_serial):
            return self._skip_existing(bundle, clean_serial, key_crop)
        return self._ingest_new(bundle, key_crop.field_key, clean_serial, "auto", force_read=force_read)

    def _skip_existing(self, bundle: PageCropBundle, serial: str, key_crop: LocalCrop) -> IngestPageResult:
        record, _ = self._repo.lookup_for_exam(serial)
        return IngestPageResult(bundle.page_index, serial, "skipped_existing", record,
                                warnings=bundle.warnings, field_crops={key_crop.field_key: key_crop.png_bytes},
                                field_statuses={key_crop.field_key: "auto"})

    def _ingest_page(self, bundle: PageCropBundle) -> IngestPageResult:
        warnings, key_crop = bundle.warnings, bundle.serial_crop
        if "TABLE_NOT_FOUND" in warnings or key_crop is None:
            return _page_for_review(bundle, None, warnings or ("MISSING_SERIAL_CROP",))

        key = key_crop.field_key
        reading = self._ocr.read_crops((key_crop,), only={key})
        raw, status = reading.get(key, ("", "needs_check"))
        if not _utf8_text(raw):
            raise ControllerError("INVALID_SERIAL", "유효한 기기 일련번호를 입력해 주세요.")
        serial = raw.strip()
        if not serial:
            return _page_for_review(bundle, None, (*warnings, "EMPTY_SERIAL"), serial_status=status)
        if self._repo.exists(serial):
            if status == "auto":
                return self._skip_existing(bundle, serial, key_crop)
            record, _ = self._repo.lookup_for_exam(serial)
            return _page_for_review(bundle, serial, (*warnings, "SERIAL_NEEDS_CHECK", "EXISTING_SERIAL_CANDIDATE"),
                                    record, status)
        return self._ingest_new(bundle, key, serial, status)

    def _pre_ai_check(
        self, png_bytes: bytes, *, kind: Literal["date_column", "field"] = "field",
    ) -> PreAICheckResult:
        if hasattr(self._cropper, "inspect_crop_before_ai"):
            return self._cropper.inspect_crop_before_ai(png_bytes, kind=kind)
        return PreAICheckResult("pass")

    def _read_new_fields(
        self, bundle: PageCropBundle, key: str, warnings: list[str],
    ) -> tuple[dict[str, str], dict[str, ValueStatus], list[str]]:
        fields = self._ocr.read_crops(bundle.local_crops, exclude={key})
        ai_crops = bundle.ai_crops
        acquisition = next((c for c in bundle.local_crops if c.field_key == "acquisition_date"), None)
        if acquisition is not None:
            raw, status = fields.get("acquisition_date", ("", "needs_check"))
            if status != "auto" or _normalized_day(raw) is None:
                png = acquisition.png_bytes
                image = SafeImage(f"acquisition_date_p{bundle.page_index}", png, hashlib.sha256(png).hexdigest())
                ai_crops = (image, *ai_crops)

        statuses: dict[str, ValueStatus] = {crop.field_key: "needs_check" for crop in bundle.local_crops}
        past_dates = []
        for crop in ai_crops:
            field_key = re.sub(r"_p\d+$", "", crop.tag)
            gate = self._pre_ai_check(
                crop.clean_png_bytes, kind="date_column" if field_key == "past_dates" else "field",
            )
            if field_key == "past_dates" and gate.status == "blank":
                statuses.setdefault(field_key, "auto")
                continue
            if gate.status != "pass":
                if gate.status == "blocked" and "AI_CROP_BLOCKED" not in warnings:
                    warnings.append("AI_CROP_BLOCKED")
                if field_key == "past_dates":
                    statuses[field_key] = "needs_check"
                else:
                    fields[field_key] = ("", "needs_check")
                continue
            if field_key == "past_dates":
                try:
                    rows = self._vision.read_past_dates(crop)
                except Exception:
                    statuses[field_key] = "needs_check"
                    continue
                statuses.setdefault(field_key, "auto")
                for day, status in rows:
                    normalized = _normalized_day(day)
                    if status == "auto" and normalized is not None:
                        past_dates.append(normalized)
                    else:
                        statuses[field_key] = "needs_check"
            else:
                try:
                    fields[field_key] = self._vision.read_field_crop(crop, field_key)
                except Exception:
                    fields[field_key] = ("", "needs_check")

        values = {}
        for name, (raw, status) in fields.items():
            if name in ("approval_date", "acquisition_date"):
                normalized = _normalized_day(raw)
                if normalized is not None:
                    raw = normalized
                elif status == "auto":
                    status = "needs_check"
            values[name] = raw.strip()
            statuses[name] = status
        return values, statuses, past_dates

    def _ingest_new(
        self, bundle: PageCropBundle, key: str, serial: str, serial_status: ValueStatus,
        *, force_read: bool = False, preview_only: bool = False,
    ) -> IngestPageResult:
        warnings = list(bundle.warnings)
        values, statuses, past_dates = self._read_new_fields(bundle, key, warnings)
        statuses[key] = serial_status
        if serial_status != "auto":
            warnings.append("SERIAL_NEEDS_CHECK")
        if statuses.get("past_dates") == "needs_check":
            warnings.append("PAST_DATES_NEEDS_CHECK")
        standard = _CATALOG_FIELDS | {key, "serial_no", "acquisition_date"}
        extra = {name: value for name, value in values.items() if name not in standard}
        record = DeviceRecord(
            serial_no=serial, model_code=values.get("model_code", ""),
            device_name=values.get("device_name", ""), maker=values.get("maker", ""),
            approval_no=values.get("approval_no", ""), approval_date=values.get("approval_date", ""),
            acquisition_date=values.get("acquisition_date", ""), extra_fields=extra or None,
            first_exam_date=min(past_dates, default=None), last_exam_date=max(past_dates, default=None),
        )
        candidates = self._repo.match_approval_catalog(
            record.approval_no, record.approval_date, record.model_code, record.maker,
        )
        if len(candidates) == 1:
            record = _apply_catalog(record, candidates[0])
            statuses.update(dict.fromkeys(_CATALOG_FIELDS, "auto"))
        elif candidates:
            warnings.append("MULTIPLE_CATALOG_CANDIDATES")
        elif self._repo.get_catalog_version() is not None:
            warnings.append("CATALOG_UNMATCHED")

        approval_day = _normalized_day(record.approval_date)
        acquisition_day = _normalized_day(record.acquisition_date)
        if acquisition_day and (
            (approval_day and approval_day > acquisition_day)
            or (record.first_exam_date and acquisition_day > record.first_exam_date)
        ):
            warnings.append("DATE_ORDER_MISMATCH")
        unchecked = any(status in ("needs_check", "failed") for name, status in statuses.items()
                        if name not in (key, "past_dates"))
        if unchecked or statuses.get("acquisition_date") != "auto" or not record.model_code:
            warnings.append("FIELD_NEEDS_CHECK")
        if not warnings and not preview_only:
            registered = self._repo.register_device(record, past_dates, overwrite_existing=force_read)
            if isinstance(registered, tuple):
                existing, _ = registered
                return IngestPageResult(bundle.page_index, serial, "skipped_existing", existing, warnings=(),
                                        field_crops={key: bundle.serial_crop.png_bytes} if bundle.serial_crop else {},
                                        field_statuses={key: "auto"})
            record = registered
        return IngestPageResult(
            bundle.page_index, serial, "needs_check" if warnings else "registered_new", record,
            catalog_candidates=tuple(candidates) if len(candidates) > 1 else (), warnings=tuple(warnings),
            field_statuses=statuses, field_crops=_field_crops(bundle), past_dates=tuple(past_dates),
        )

    def preview_record_page(self, source: str | Path, page_index: int, *, confirmed_serial: str | None = None,
                            expected_sha: str | None = None) -> dict:
        """Read a single page without updating any device, even for a known serial."""
        if expected_sha is not None:
            with _record_snapshot(source) as (snapshot, digest):
                if digest != expected_sha:
                    raise ControllerError("RECORD_FILE_CHANGED", "Reload the changed document before correcting this page")
                return self.preview_record_page(snapshot, page_index, confirmed_serial=confirmed_serial)
        bundle, = self._cropper.crop_document(
            source, None, user_dir=self._user_preset_dir, page_indices=(page_index,))
        key = bundle.serial_crop
        if "TABLE_NOT_FOUND" in bundle.warnings:
            return {"status": "not_record", "warnings": bundle.warnings}
        if not key or "TABLE_LAYOUT_MISMATCH" in bundle.warnings:
            return {"status": "needs_check", "warnings": bundle.warnings}
        if confirmed_serial is None:
            serial, status = self._ocr.read_crops((key,), only={key.field_key}).get(
                key.field_key, ("", "needs_check"))
        else:
            serial, status = confirmed_serial, "auto"
        if not _utf8_text(serial) or not serial.strip() or status != "auto":
            return {"status": "needs_serial", "serial": serial, "crop": key.png_bytes}
        result = self._ingest_new(bundle, key.field_key, serial.strip(), "auto", preview_only=True)
        matches = cast(RecordImportIndex, self._repo).record_candidates(serial.strip())
        return {"status": "existing_candidate" if matches else "new_candidate",
                "candidates": matches, "record": result.record, "dates": result.past_dates,
                "warnings": result.warnings, "field_statuses": result.field_statuses,
                "field_crops": result.field_crops}

    def preview_record_files(self, sources: Sequence[str | Path]):
        """Yield independent outcomes; the importer may confirm each successful page immediately."""
        for source in sources:
            try:
                with _record_snapshot(source) as (snapshot, digest):
                    count = cast(RecordPageCounter, self._cropper).record_page_count(snapshot)
                    for index in range(count):
                        identity = {"source": str(source), "file_sha": digest, "page_index": index}
                        try:
                            prior = cast(RecordImportIndex, self._repo).imported_record_page(digest, index)
                            outcome = ({"status": "already_imported", "page": prior} if prior
                                       else self.preview_record_page(snapshot, index))
                        except Exception as exc:
                            outcome = {"status": "failed", "error": str(exc)}
                        yield {**identity, **outcome}
            except Exception as exc:
                yield {"source": str(source), "page_index": None, "status": "failed", "error": str(exc)}

    def record_candidates(self, manufacturer_serial: str) -> list[int]:
        return cast(RecordImportIndex,self._repo).record_candidates(manufacturer_serial)

    def imported_record_page(self, file_sha: str, page_index: int) -> dict | None:
        return cast(RecordImportIndex,self._repo).imported_record_page(file_sha,page_index)

    def equipment_record_pages(self, equipment_id: int) -> list[dict]:
        return cast(RecordImportIndex,self._repo).equipment_record_pages(equipment_id)

    def confirm_record_page(self, file_sha: str, page_index: int, record: DeviceRecord,
                            confirmed_dates: Sequence[str], *, equipment_id: int | None = None) -> dict:
        return cast(RecordImportIndex,self._repo).confirm_record_page(
            file_sha,page_index,record,confirmed_dates,equipment_id=equipment_id)

    def confirm_device(
        self, record: DeviceRecord, past_dates: list[str] | None = None,
        *, selected_candidate: ApprovalCatalogEntry | None = None,
    ) -> DeviceRecord:
        if selected_candidate is not None:
            record = _apply_catalog(record, selected_candidate)
        return self._repo.register_device(record, past_dates or [])

    def import_approval_catalog(self, path: str | Path, *, source_version: str = "") -> int:
        return self._repo.import_approval_catalog(path, source_version=source_version)

    def match_approval_catalog(
        self, approval_no: str, approval_date: str, model_code: str, maker: str = "",
    ) -> list[ApprovalCatalogEntry]:
        return self._repo.match_approval_catalog(approval_no, approval_date, model_code, maker)

    def check_catalog_notice(self, *, timeout_sec: float = 2.0, notice_url: str = "") -> str | None:
        if self._notice_fetcher is None:
            return None
        try:
            remote = _latest_notice(self._notice_fetcher(notice_url, timeout_sec))
            if remote is not None:
                current = self._repo.get_catalog_version()
                local = _latest_notice(current) if current else None
                if local is None or remote.family != local.family or remote.version > local.version:
                    return f"신규 공고 확인 필요: {remote.token} (현재: {current or '미적재'})"
        except Exception:
            return None
        return None

    def search_devices(self, query: str) -> list[DeviceRecord]:
        return self._repo.search(query)

    def equipment_detail(self, equipment_id: int) -> dict:
        return self._repo.equipment_detail(equipment_id)

    def find_equipment(self, sticker: str) -> dict | None:
        return self._repo.find_equipment(sticker)

    def search_equipment(self, query: str = "") -> list[dict]:
        return self._repo.search_equipment(query)

    def create_equipment(self, sticker: str | None = None, *, model: str = "", name: str = "") -> dict:
        return self._repo.create_equipment(sticker, model=model, name=name)

    def set_equipment_sticker(self, equipment_id: int, sticker: str, *, expected: str | None,
                              expected_revision: int) -> dict:
        return self._repo.set_equipment_sticker(equipment_id, sticker, expected=expected,
                                                expected_revision=expected_revision)

    def link_b3_equipment(self, equipment_id: int, b3_equipment_id: int, *, expected_serial: str,
                          expected_sticker: str | None, expected_revision: int, expected_b3_revision: int) -> dict:
        return self._repo.link_b3_equipment(equipment_id, b3_equipment_id, expected_serial=expected_serial,
                                            expected_sticker=expected_sticker, expected_revision=expected_revision,
                                            expected_b3_revision=expected_b3_revision)

    def update_serial(self, old_serial: str, new_serial: str, *, equipment_id: int | None = None,
                      expected_revision: int | None = None) -> None:
        if equipment_id is None and expected_revision is None:
            return self._repo.update_serial(old_serial, new_serial)
        self._repo.update_serial(old_serial, new_serial, equipment_id=equipment_id, expected_revision=expected_revision)

    def list_model_specs(self) -> list[ModelSpec]:
        return self._repo.list_model_specs()

    def prepare_session(self, serial_no: str) -> tuple[DeviceRecord | None, ModelSpec]:
        return self._repo.lookup_for_exam(serial_no)

    def has_model_spec(self, model_code: str) -> bool:
        return self._repo.has_model_spec(model_code)

    def resolve_exam_target(self, serial_no: str, *, model_code_hint: str = "") -> ExamTarget:
        if hasattr(self._repo, "resolve_exam_target"):
            return self._repo.resolve_exam_target(serial_no, model_code_hint=model_code_hint)
        record, spec = self._repo.lookup_for_exam(serial_no)
        return ExamTarget(
            serial_no=serial_no, record=record, spec=spec, device_registered=record is not None,
            spec_mode="enum_locked" if spec.has_enum_rules else "open_discovery",
            allowed_screen_types=spec.allowed_screen_types, inferred_category=spec.category,
        )

    def save_model_spec(self, spec: ModelSpec) -> None:
        self._repo.upsert_model_spec(spec)

    def detect_cells_for_editor(
        self, source: str | Path, *, page_index: int = 0, preset_path: str | Path | None = None,
        h_bar_ratio: float | None = None, v_bar_ratio: float | None = None,
    ) -> dict[str, list[tuple[float, float, float, float]]]:
        return self._cropper.detect_cells_for_editor(
            source, page_index=page_index, preset_path=preset_path,
            h_bar_ratio=h_bar_ratio, v_bar_ratio=v_bar_ratio,
        )

    def list_presets(self, user_dir: str | Path | None = None) -> list[str]:
        return self._cropper.list_presets(self._user_preset_dir if user_dir is None else user_dir)

    def get_preset(self, preset_id: str, *, user_dir: str | Path | None = None) -> dict[str, Any]:
        if preset_id not in self.list_presets(user_dir):
            raise B3Error("PRESET_NOT_FOUND", f"Unknown preset: {preset_id}")
        directory = self._user_preset_dir if user_dir is None else user_dir
        path = None if preset_id == "ktl_record_default" else Path(directory) / f"{preset_id}.json"
        return _read_preset("doc_ktl_record.json", path)

    def save_preset(self, preset_data: dict, user_dir: str | Path) -> Path:
        saved = self._cropper.save_preset(preset_data, user_dir)
        if self._user_preset_dir is None:
            self._user_preset_dir = user_dir
        return saved

    def delete_preset(self, preset_id: str, user_dir: str | Path) -> None:
        self._cropper.delete_preset(preset_id, user_dir)

    def read_exam_photos(
        self, photo_paths: Sequence[str | Path], spec: ModelSpec,
        mask_preset_path: str | Path | None = None,
    ) -> tuple[MaskedBatch, list[PhotoValue]]:
        batch = self._masker.mask_photos(photo_paths, mask_preset_path)
        return batch, self._vision.read_screens(batch.screens, spec)

    def read_exam_by_serial(
        self, serial_no: str, photo_paths: Sequence[str | Path], *,
        mask_preset_path: str | Path | None = None, model_code_hint: str = "",
    ) -> ExamSessionReadResult:
        target = self.resolve_exam_target(serial_no, model_code_hint=model_code_hint)
        batch, values = self.read_exam_photos(photo_paths, target.spec, mask_preset_path=mask_preset_path)
        return ExamSessionReadResult(target=target, batch=batch, values=tuple(values))

    def finalize_and_export(
        self, serial_no: str, exam_date: str, batch: MaskedBatch,
        confirmed_values: Sequence[tuple[str, ConvertMode] | PhotoValue], out_path: str | Path, *,
        fmt: Literal["csv", "txt"] = "csv", encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig",
        prev_exam_override: str | None = None, edits: Sequence[ValueEdit] = (),
        retry_key: str | None = None,
    ) -> Path:
        session = (serial_no, exam_date, batch, confirmed_values, prev_exam_override, edits)
        return self.finalize_batch_and_export([session], out_path, fmt=fmt, encoding=encoding, retry_key=retry_key)

    def _prepare_exam(
        self, exam_date: str, batch: MaskedBatch, confirmed_values: Sequence[tuple[str, ConvertMode] | PhotoValue],
    ) -> tuple[str, tuple[str, ...]]:
        if not confirmed_values or any(
            isinstance(item, PhotoValue) and item.status in ("needs_check", "failed")
            for item in confirmed_values
        ):
            raise ControllerError("UNCONFIRMED_VALUES", "모든 측정값을 확인해 주세요.")
        day = _normalized_day(exam_date)
        if day is None:
            raise ControllerError("INVALID_EXAM_DATE", "유효한 검사 날짜를 입력해 주세요.")
        # Legacy callers can supply only photo hashes or positional values, without screen bytes.
        count = len(batch.screens) or len(batch.sha256_by_name) or len(confirmed_values)
        if len(confirmed_values) != count:
            raise ControllerError("PHOTO_VALUE_COUNT", "사진마다 측정값을 하나씩 확인해 주세요.")
        by_index = {}
        for position, item in enumerate(confirmed_values):
            index = item.photo_index if isinstance(item, PhotoValue) else position
            if type(index) is not int or not 0 <= index < count or index in by_index:
                raise ControllerError("INVALID_PHOTO_INDEX", "측정값의 사진 번호를 확인해 주세요.")
            raw, convert = (item.raw_value, item.convert) if isinstance(item, PhotoValue) else item
            by_index[index] = (raw, convert)
        return day, tuple(self._exporter.format_value(*by_index[index]) for index in range(count))

    def save_inspection(self, equipment_id: int, visit_id: str, *, expected_version: int, request_key: str,
                        state: str, exam_date: str | None, photos: Sequence[str], record_pages: Sequence[int],
                        results: dict) -> dict:
        if "review_fields" in results:
            raise ValueError("Use save_reviewed_inspection for source-bound evidence")
        return cast(InspectionVersionReader,self._repo).save_inspection(
            equipment_id,visit_id,expected_version=expected_version,request_key=request_key,state=state,
            exam_date=exam_date,photos=photos,record_pages=record_pages,results=results)

    def inspection_version(self, visit_id: str, version: int | None = None) -> dict:
        return cast(InspectionVersionReader,self._repo).inspection_version(visit_id,version)

    def set_ocr_collection(self, enabled: bool) -> None:
        cast(ReviewDatasetRepository, self._repo).set_ocr_collection(enabled)

    def ocr_collection_enabled(self) -> bool:
        return cast(ReviewDatasetRepository, self._repo).ocr_collection_enabled()

    def save_reviewed_inspection(self, *, inspection: dict, samples: Sequence[dict] = (),
                                 session: "LcdExamSession | None" = None) -> dict:
        """Confirm UI field selections using the configured reader or a live B3 LCD session."""
        capture = self._review_capture
        if session is not None:
            from .lcd_session import LcdExamSession
            if not isinstance(session, LcdExamSession):
                raise ValueError("Supply the LCD session returned by open_lcd_session")
            capture = session.capture_review_pixels
        return save_selected_fields(
            self._repo, inspection=inspection, selections=samples, capture=capture,
            reader_version=self._review_reader_version, png_size=self._review_png_size,
            verify_panel_field=self._review_verify_field, format_value=self._exporter.format_value)

    def review_samples(self, visit_id: str, version: int) -> list[dict]:
        return cast(ReviewDatasetRepository, self._repo).review_samples(visit_id, version)

    def review_sample(self, sample_id: int) -> dict:
        return cast(ReviewDatasetRepository, self._repo).review_sample(sample_id)

    def export_review_samples(self, sample_ids: Sequence[int], out_path: str | Path) -> Path:
        return export_review_samples(self._repo, sample_ids, out_path)

    def equipment_inspections(self, equipment_id: int) -> list[dict]:
        return cast(InspectionVersionReader,self._repo).equipment_inspections(equipment_id)

    def previous_inspection(self, equipment_id: int, exam_date: str | None, *, exclude_visit: str = "",
                            exclude_b3_exam_log_id: int | None = None) -> dict:
        return cast(InspectionVersionReader,self._repo).previous_inspection(
            equipment_id,exam_date,exclude_visit=exclude_visit,exclude_b3_exam_log_id=exclude_b3_exam_log_id)

    def export_inspection_versions(
        self, selections: Sequence[tuple[str, int]], out_path: str | Path, *,
        fmt: Literal["csv", "txt"] = "csv", encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig",
    ) -> Path:
        """Reprint exactly the selected confirmed versions without inserting another inspection."""
        rows = []
        for visit_id, version in selections:
            if type(version) is not int or version < 1:
                raise ControllerError("INVALID_VERSION", "Choose a specific confirmed version")
            visit = cast(InspectionVersionReader, self._repo).inspection_version(visit_id, version)
            snapshot = visit["snapshot"]
            results, equipment = snapshot["results"], snapshot["equipment"]
            values = results.get("values")
            first = results.get("photo_first")
            if (visit["state"] != "confirmed" or not isinstance(values, list) or not values
                    or not all(isinstance(v, str) and v.strip() for v in values)
                    or not isinstance(first, str) or not first.strip() or "maker" not in equipment
                    or "approval_no" not in equipment or snapshot.get("export_unavailable")
                    or (results.get("b3_exam_log_id") is not None and snapshot.get("export_basis_version") != 1)):
                raise ControllerError("MISSING_EXPORT_SNAPSHOT", "The selected version lacks a confirmed output row")
            serial = equipment.get("manufacturer_serial") or ""
            record = DeviceRecord(serial, equipment["model"], equipment["name"], equipment.get("maker", ""),
                                  equipment.get("approval_no", ""), "", "")
            override = snapshot.get("export_previous_override")
            rows.append(ExportRow(first, serial, record, tuple(values), snapshot["previous_exam"]["date"] or ""
                                  if override is None else override))
        return self._exporter.export(rows, out_path, fmt=fmt, encoding=encoding)

    def finalize_batch_and_export(
        self, sessions: Sequence[ExamSession], out_path: str | Path, *,
        fmt: Literal["csv", "txt"] = "csv", encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig",
        retry_key: str | None = None,
    ) -> Path:
        """Reuse a retry_key for the same inspection to re-export its frozen rows."""
        if retry_key is not None and (not _utf8_text(retry_key) or not retry_key.strip()):
            raise ControllerError("INVALID_RETRY_KEY", "유효한 재시도 식별자를 입력해 주세요.")
        exams = []
        for serial, exam_date, batch, values, prev_exam_override, edits in sessions:
            day, formatted = self._prepare_exam(exam_date, batch, values)
            exams.append(ConfirmedPhotoExam(serial, day, batch.photo_first, formatted,
                                            dict(batch.sha256_by_name), prev_exam_override, tuple(edits)))

        def publish(records: list[DeviceRecord | None]) -> Path:
            rows = [ExportRow(exam.photo_first, exam.serial_no, record, exam.values, exam.prev_exam_override)
                    for exam, record in zip(exams, records, strict=True)]
            return self._exporter.export(rows, out_path, fmt=fmt, encoding=encoding)

        return self._repo.export_photo_batch(exams, publish, retry_key=retry_key)
