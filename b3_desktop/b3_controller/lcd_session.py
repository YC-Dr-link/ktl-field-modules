"""One masked photo batch, from LCD discovery through reviewed export."""

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Literal

from b3_cropper.contracts import (
    ChunkReviewItem, DeviceRecord, ExportRow, FieldChunk, MaskedBatch, Stage1Result,
    TemplateFieldSpec, TemplateSpec, TileSheetBundle,
)

from .protocols import (
    Exporter, LcdDeviceRepository, PhotoMasker, Stage1Extractor, Stage2CpuProcessor, Stage3QualityGate,
)
from .service import ControllerError, _normalized_day

_ItemKey = tuple[int, int, str]
_AUTO_UNKNOWN = "auto_non_lcd_unknown"


@dataclass(frozen=True)
class _ReadRequest:
    token: int
    indices: tuple[int, ...]
    templates: dict[str, TemplateSpec]


class LcdExamSession:
    def __init__(
        self, serial_no: str, photo_paths: Sequence[str | Path], *, masker: PhotoMasker,
        repo: LcdDeviceRepository, exporter: Exporter, stage1: Stage1Extractor,
        stage2: Stage2CpuProcessor, stage3: Stage3QualityGate,
        compose_sheets: Callable[..., tuple[TileSheetBundle, ...]], render_diag_png: Callable[[bytes], bytes],
        mask_preset_path: str | Path | None = None, session_uuid: str | None = None,
    ) -> None:
        self.serial_no = serial_no.strip()
        if not self.serial_no:
            raise ControllerError("INVALID_SERIAL", "기기 일련번호를 입력해 주세요.")
        self.session_uuid = str(uuid.uuid4()) if session_uuid is None else session_uuid
        self.batch: MaskedBatch = masker.mask_photos(photo_paths, mask_preset_path)
        self.device: DeviceRecord | None = repo.lookup_for_exam(self.serial_no)[0]
        self.templates = {t.template_key: t for t in repo.list_serial_templates(self.serial_no)}
        self.request_token = 0
        self.stage1_by_photo: dict[int, Stage1Result] = {}
        self.preview_panel_by_photo: dict[int, bytes] = {}
        self.excluded_photos: dict[int, str] = {}
        self.items: dict[_ItemKey, ChunkReviewItem] = {}
        self._manual_excluded: set[int] = set()
        self._lock = RLock()
        self._repo = repo
        self._exporter = exporter
        self._stage1 = stage1
        self._stage2 = stage2
        self._stage3 = stage3
        self._compose_sheets = compose_sheets
        self._render_diag_png = render_diag_png
        self._snapshot: tuple[int, ExportRow, DeviceRecord] | None = None

    def _require_open(self) -> None:
        if self._snapshot is not None:
            raise ControllerError("EXAM_ALREADY_FINALIZED", "이미 저장한 검사입니다.")

    def issue_request_token(self) -> int:
        with self._lock:
            self._require_open()
            self.request_token += 1
            return self.request_token

    def _check_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < len(self.batch.screens):
            raise ControllerError("INVALID_PHOTO_INDEX", f"사진 번호를 확인해 주세요: {index}")

    def _indices(self, indices: Sequence[int] | None) -> tuple[int, ...]:
        targets = range(len(self.batch.screens)) if indices is None else indices
        for index in targets:
            self._check_index(index)
        return tuple(i for i in dict.fromkeys(targets) if i not in self._manual_excluded)

    def _drop_items(self, indices: set[int]) -> None:
        for key in list(self.items):
            if key[0] in indices:
                del self.items[key]

    def _invalidate(self, indices: set[int]) -> None:
        self._drop_items(indices)
        for index in indices:
            self.stage1_by_photo.pop(index, None)
            self.preview_panel_by_photo.pop(index, None)
            if index not in self._manual_excluded:
                self.excluded_photos.pop(index, None)

    def _begin_read(self, indices: tuple[int, ...], templates: dict[str, TemplateSpec]) -> _ReadRequest:
        token = self.issue_request_token()
        self._invalidate(set(indices))
        return _ReadRequest(token, indices, templates.copy())

    def commit_pipeline_output(
        self, token: int, *, stage1_by_photo: Mapping[int, Stage1Result],
        preview_panel_by_photo: Mapping[int, bytes], excluded_photos: Mapping[int, str],
        items: Mapping[_ItemKey, ChunkReviewItem],
    ) -> None:
        """Publish one complete response only while its request is still current."""
        with self._lock:
            if token != self.request_token:
                raise ControllerError("STALE_REQUEST_TOKEN", "이전 판독 요청의 결과입니다.")
            self._require_open()
            self.stage1_by_photo.update(stage1_by_photo)
            self.preview_panel_by_photo.update(preview_panel_by_photo)
            self.excluded_photos.update(excluded_photos)
            self.items.update(items)

    def run_pipeline(self, photo_indices: Sequence[int] | None = None) -> None:
        with self._lock:
            request = self._begin_read(self._indices(photo_indices), self.templates)
        self._read(request)

    def _read(self, request: _ReadRequest) -> None:
        photos = [self.batch.screens[i] for i in request.indices]
        results = self._stage1.extract_photos(photos, list(request.templates.values())) if photos else []
        readings = {}
        previews = {}
        exclusions = {}
        pending = []
        for result in results:
            # Stage 1 numbers the submitted subset, while Stage 2 embeds the batch index in chunk IDs.
            index = request.indices[result.photo_index]
            photo = self.batch.screens[index]
            s1 = replace(result, photo_index=index)
            readings[index] = s1
            if s1.status == "unknown" or s1.screen_type == "unknown":
                exclusions[index] = _AUTO_UNKNOWN
            elif s1.status == "discovery" and s1.lcd_box_ltrb is not None:
                previews[index], _ = self._stage2.extract_lcd_panel(photo, s1)
            elif s1.status == "ok" and s1.screen_type in request.templates:
                template = request.templates[s1.screen_type]
                previews[index], _ = self._stage2.extract_lcd_panel(
                    photo, s1, panel_mode=template.panel_mode, canon_wh=(template.canon_w, template.canon_h),
                )
                fields = {field.field_key: field for field in template.fields}
                values = s1.values_dict()
                for chunk in self._stage2.slice_chunks(photo, s1, template):
                    pending.append((chunk, fields[chunk.field_key], values.get(chunk.field_key, "").strip()))
        self.commit_pipeline_output(
            request.token, stage1_by_photo=readings, preview_panel_by_photo=previews,
            excluded_photos=exclusions, items=self._review_chunks(pending),
        )

    def _review_chunks(
        self, pending: Sequence[tuple[FieldChunk, TemplateFieldSpec, str]],
    ) -> dict[_ItemKey, ChunkReviewItem]:
        items = {}
        valid_chunks = []
        for chunk, field, raw in pending:
            valid = bool(raw and re.fullmatch(field.format_regex, raw))
            key = (chunk.photo_index, chunk.template_revision, chunk.field_key)
            items[key] = ChunkReviewItem(
                photo_index=chunk.photo_index, template_key=chunk.template_key,
                template_revision=chunk.template_revision, field_key=chunk.field_key,
                source_sha256=chunk.source_sha256, lcd_box_ltrb=chunk.lcd_box_ltrb, rot_cw=chunk.rot_cw,
                chunk_png_bytes=chunk.chunk_png_bytes, diag_png_bytes=self._render_diag_png(chunk.chunk_png_bytes),
                ai_raw_value=raw, final_value=raw, convert=field.convert, export_csv=field.export_csv,
                export_order=field.export_order, gate_verdict="unverified" if valid else "fail_format",
            )
            if valid:
                valid_chunks.append((chunk, key, field.caution_count))
        if valid_chunks:
            sheets = self._compose_sheets([chunk for chunk, _, _ in valid_chunks], max_slots_per_sheet=9)
            verdicts = self._stage3.evaluate_sheets(sheets)
            for chunk, key, caution in valid_chunks:
                verdict = verdicts.get(chunk.chunk_id)
                if verdict is not None:
                    auto = verdict.decision == "PASS" and verdict.verdict_code == "pass" and caution == 0
                    items[key] = replace(items[key], gate_verdict=verdict.verdict_code,
                                         status="auto" if auto else "needs_check")
        return items

    def save_template_and_reread(
        self, template: TemplateSpec, *, photo_indices: Sequence[int] | None = None,
    ) -> TemplateSpec:
        with self._lock:
            self._require_open()
            indices = self._indices(photo_indices)
            previous = self.templates.get(template.template_key)
            saved = self._repo.upsert_serial_template(self.serial_no, template)
            self.templates[saved.template_key] = saved
            self.device = self._repo.lookup_for_exam(self.serial_no)[0]
            matched = {i for i, s1 in self.stage1_by_photo.items() if s1.screen_type == saved.template_key}
            if photo_indices is None:
                # Keep reviews of other successfully matched screens intact.
                indices = tuple(i for i in indices if i in matched or i not in self.stage1_by_photo
                                or self.stage1_by_photo[i].status != "ok")
            if previous != saved:
                # Regex, conversion and caution edits can retain the same geometry revision.
                self._invalidate(matched - set(indices))
            request = self._begin_read(indices, self.templates)
        self._read(request)
        return saved

    def assign_template_and_reread(self, photo_index: int, template_key: str) -> list[ChunkReviewItem]:
        with self._lock:
            self._require_open()
            self._check_index(photo_index)
            if template_key not in self.templates:
                raise ControllerError("TEMPLATE_NOT_FOUND", "등록된 화면 템플릿을 선택해 주세요.")
            if photo_index in self._manual_excluded:
                raise ControllerError("PHOTO_EXCLUDED", "수동으로 제외한 사진입니다.")
            request = self._begin_read((photo_index,), {template_key: self.templates[template_key]})
        self._read(request)
        return [item for item in self.active_items() if item.photo_index == photo_index]

    def exclude_photo(self, photo_index: int, reason: str) -> None:
        with self._lock:
            self._check_index(photo_index)
            if not reason.strip():
                raise ControllerError("MISSING_EXCLUDE_REASON", "제외 사유를 입력해 주세요.")
            self.issue_request_token()
            self._drop_items({photo_index})
            self._manual_excluded.add(photo_index)
            self.excluded_photos[photo_index] = reason.strip()

    def active_items(self) -> list[ChunkReviewItem]:
        with self._lock:
            return sorted(
                (item for item in self.items.values() if item.photo_index not in self.excluded_photos
                 and item.template_key in self.templates
                 and item.template_revision == self.templates[item.template_key].revision),
                key=lambda item: (item.photo_index, item.export_order, item.field_key),
            )

    def confirm_all_auto(self) -> int:
        with self._lock:
            self._require_open()
            count = 0
            for item in self.active_items():
                if item.status == "auto" and item.review_action == "pending":
                    key = (item.photo_index, item.template_revision, item.field_key)
                    self.items[key] = replace(item, status="resolved", review_action="auto_confirmed")
                    count += 1
            return count

    def _field(self, index: int, revision: int | None, field_key: str) -> tuple[_ItemKey, ChunkReviewItem]:
        self._require_open()
        self._check_index(index)
        reading = self.stage1_by_photo.get(index)
        template = self.templates.get(reading.screen_type) if reading is not None else None
        if template is not None and index not in self.excluded_photos:
            key = (index, template.revision, field_key)
            if key in self.items and revision in (None, template.revision):
                return key, self.items[key]
        raise ControllerError("FIELD_NOT_FOUND", "현재 템플릿의 판독 필드를 찾을 수 없습니다.")

    def approve_field(
        self, photo_index: int, field_key: str, *, template_revision: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, template_revision, field_key)
            self.items[key] = replace(item, status="resolved", exclude_reason="",
                                      review_action="auto_confirmed" if item.status == "auto" else "force_approved")
            return self.items[key]

    def edit_field(
        self, photo_index: int, field_key: str, new_value: str, *, template_revision: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, template_revision, field_key)
            value = new_value.strip()
            if not value:
                raise ControllerError("INVALID_VALUE", "수정할 값을 입력해 주세요.")
            if item.export_csv:
                self._exporter.format_value(value, item.convert)
            self.items[key] = replace(item, final_value=value, status="resolved", review_action="edited",
                                      exclude_reason="")
            return self.items[key]

    def exclude_field(
        self, photo_index: int, field_key: str, reason: str, *, template_revision: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, template_revision, field_key)
            if not reason.strip():
                raise ControllerError("MISSING_EXCLUDE_REASON", "제외 사유를 입력해 주세요.")
            self.items[key] = replace(item, status="resolved", review_action="excluded", exclude_reason=reason.strip())
            return self.items[key]

    def can_finalize(self) -> bool:
        with self._lock:
            active = self.active_items()
            covered = {item.photo_index for item in active}
            for i in range(len(self.batch.screens)):
                if i not in self.excluded_photos and (
                    i not in covered or i not in self.stage1_by_photo or self.stage1_by_photo[i].status != "ok"
                ):
                    return False
            return (all(item.review_action != "pending" for item in active)
                    and any(item.export_csv and item.review_action != "excluded" for item in active))

    def finalize_exam(
        self, out_path: str | Path, *, exam_date: str | None = None, fmt: Literal["csv", "txt"] = "csv",
        encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig", prev_exam_override: str | None = None,
    ) -> Path:
        with self._lock:
            if not self.can_finalize():
                raise ControllerError("UNCONFIRMED_VALUES", "미확정 필드가 남아 있어 내보낼 수 없습니다.")
            day = _normalized_day(exam_date or self.batch.inferred_exam_date)
            if day is None:
                raise ControllerError("INVALID_EXAM_DATE", "유효한 검사 날짜를 입력해 주세요.")
            if self._snapshot is None:
                active = self.active_items()
                values = [self._exporter.format_value(item.final_value, item.convert) for item in active
                          if item.export_csv and item.review_action != "excluded"]
                log_id, previous, updated = self._repo.finalize_lcd_exam(
                    session_uuid=self.session_uuid, serial_no=self.serial_no, exam_date=day,
                    photo_first=self.batch.photo_first, formatted_values=values,
                    sha256_by_name=self.batch.sha256_by_name, chunks=active,
                )
                row = ExportRow(self.batch.photo_first, self.serial_no, replace(updated, last_exam_date=previous),
                                tuple(values), prev_exam_override)
                # The repository returns the previous date only on the first commit.
                self._snapshot = log_id, row, updated
            log_id, row, updated = self._snapshot
            if prev_exam_override is not None:
                row = replace(row, prev_exam_override=prev_exam_override)
            saved = self._exporter.export([row], out_path, fmt=fmt, encoding=encoding)
            self._repo.mark_exam_exported(log_id)
            self.device = updated
            return saved
