"""One masked photo batch, from LCD discovery through reviewed export."""

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Literal

from b3_cropper.contracts import (
    B3Error, ChunkReviewItem, DeviceRecord, ExportRow, FieldChunk, MaskedBatch, Stage1Result,
    TemplateFieldSpec, TemplateSpec, TileSheetBundle,
)

from .protocols import (
    Exporter, LcdDeviceRepository, PhotoMasker, Stage1Extractor, Stage2CpuProcessor, Stage3QualityGate,
)
from .service import ControllerError, _normalized_day, _utf8_text

_ItemKey = tuple[int, int, str]
_AUTO_UNKNOWN = "auto_non_lcd_unknown"
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")
# Bound both the input and its exponent before fixed-point formatting can expand it.
_DECIMAL_LIMIT = 256


def _bounded_decimal(value: str) -> bool:
    if len(value) > _DECIMAL_LIMIT:
        return False
    match = _DECIMAL.fullmatch(value)
    return match is not None and abs(int(match[1] or 0)) <= _DECIMAL_LIMIT


def _check_row_encoding(row: ExportRow, encoding: str) -> None:
    if encoding not in ("utf-8-sig", "cp949"):
        raise ControllerError("ENCODING_ERROR", "지원하지 않는 내보내기 인코딩입니다.")
    fields = [row.photo_first, row.serial_no, *row.formatted_values]
    if row.record is not None:
        fields.extend((row.record.approval_no, row.record.maker))
    if row.prev_exam_override is not None:
        fields.append(row.prev_exam_override)
    elif row.record is not None and row.record.last_exam_date is not None:
        fields.append(row.record.last_exam_date)
    try:
        for field in fields:
            field.encode(encoding)
    except UnicodeEncodeError as exc:
        raise ControllerError("ENCODING_ERROR", f"{encoding}으로 내보낼 수 없는 문자가 있습니다.") from exc


@dataclass(frozen=True)
class ExportResult:
    exam_log_id: int
    csv_path: Path
    txt_path: Path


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
        resume_without_photos: bool = False,
    ) -> None:
        if not _utf8_text(serial_no) or not serial_no.strip():
            raise ControllerError("INVALID_SERIAL", "기기 일련번호를 입력해 주세요.")
        self.serial_no = serial_no.strip()
        if session_uuid is not None and (
            type(session_uuid) is not str or not _utf8_text(session_uuid) or not session_uuid.strip()
        ):
            raise ControllerError("INVALID_SESSION_UUID", "유효한 검사 세션 ID를 입력해 주세요.")
        self.session_uuid = str(uuid.uuid4()) if session_uuid is None else session_uuid
        self._resume_without_photos = resume_without_photos and session_uuid is not None and not photo_paths
        if self._resume_without_photos:
            self.batch = MaskedBatch("", "", (), {})
        else:
            self.batch = masker.mask_photos(photo_paths, mask_preset_path)
        self._bound_device_id = repo.get_device_id(self.serial_no) if hasattr(repo, "get_device_id") else None
        self.device: DeviceRecord | None = repo.lookup_for_exam(self.serial_no)[0]
        self.templates = {t.template_key: t for t in repo.list_serial_templates(self.serial_no)}
        self.request_token = 0
        self._latest_dispatched_token: dict[int, int] = {}
        self._in_flight: dict[int, _ReadRequest] = {}
        self.photo_generation: dict[int, int] = {}
        self.active_template_by_photo: dict[int, tuple[str, int, int]] = {}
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
        self._snapshot: tuple[int, ExportRow] | None = None

    def _require_open(self) -> None:
        if self._snapshot is not None:
            raise ControllerError("EXAM_ALREADY_FINALIZED", "이미 저장한 검사입니다.")

    def issue_request_token(self) -> int:
        with self._lock:
            self._require_open()
            self.request_token += 1
            self._latest_dispatched_token.clear()
            return self.request_token

    @property
    def in_flight_photos(self) -> set[int]:
        with self._lock:
            return {i for request in self._in_flight.values() for i in request.indices}

    def _check_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < len(self.batch.screens):
            raise ControllerError("INVALID_PHOTO_INDEX", f"사진 번호를 확인해 주세요: {index}")

    def _indices(self, indices: Sequence[int] | None) -> tuple[int, ...]:
        targets = range(len(self.batch.screens)) if indices is None else indices
        for index in targets:
            self._check_index(index)
        excluded = self.excluded_photos if indices is None else self._manual_excluded
        return tuple(i for i in dict.fromkeys(targets) if i not in excluded)

    def _drop_items(self, indices: set[int]) -> None:
        for key in list(self.items):
            if key[0] in indices:
                del self.items[key]

    def _invalidate(self, indices: set[int]) -> None:
        self._drop_items(indices)
        for index in indices:
            self.active_template_by_photo.pop(index, None)
            self.stage1_by_photo.pop(index, None)
            self.preview_panel_by_photo.pop(index, None)
            if index not in self._manual_excluded:
                self.excluded_photos.pop(index, None)

    def _begin_read(self, indices: tuple[int, ...], templates: dict[str, TemplateSpec]) -> _ReadRequest:
        self._require_open()
        self.request_token += 1
        self._latest_dispatched_token.update(dict.fromkeys(indices, self.request_token))
        request = _ReadRequest(self.request_token, indices, templates.copy())
        self._in_flight[request.token] = request
        return request

    def commit_pipeline_output(
        self, token: int, *, stage1_by_photo: Mapping[int, Stage1Result],
        preview_panel_by_photo: Mapping[int, bytes], excluded_photos: Mapping[int, str],
        items: Mapping[_ItemKey, ChunkReviewItem],
        crop_errors: Mapping[int, Exception] | None = None,
    ) -> None:
        """Atomically replace the photos for which this response is still current."""
        with self._lock:
            request = self._in_flight.get(token)
            if request is None:
                if token != self.request_token:
                    raise ControllerError("STALE_REQUEST_TOKEN", "이전 판독 요청의 결과입니다.")
                indices = set(stage1_by_photo) | set(preview_panel_by_photo) | set(excluded_photos)
                indices.update(key[0] for key in items)
            else:
                indices = {i for i in request.indices if self._latest_dispatched_token.get(i) == token}
                # A template save can also supersede a candidate before its first publication.
                for i, reading in stage1_by_photo.items():
                    if request.templates.get(reading.screen_type) != self.templates.get(reading.screen_type):
                        indices.discard(i)
                if request.indices and not indices:
                    raise ControllerError("STALE_REQUEST_TOKEN", "이전 판독 요청의 결과입니다.")
            self._require_open()
            # A failed crop cannot replace an operator's existing review. Independent
            # photos in the same request can still publish their results.
            preserved = {}
            if crop_errors:
                reviewed = {item.photo_index for item in self.active_items() if item.review_action != "pending"}
                preserved = {i: exc for i, exc in crop_errors.items() if i in indices and i in reviewed}
                indices.difference_update(preserved)
            self._publish(indices - self._manual_excluded, stage1_by_photo, preview_panel_by_photo,
                          excluded_photos, items)
            if preserved:
                raise next(iter(preserved.values()))

    def _publish(
        self, indices: set[int], readings: Mapping[int, Stage1Result], previews: Mapping[int, bytes],
        exclusions: Mapping[int, str], items: Mapping[_ItemKey, ChunkReviewItem],
    ) -> None:
        self._invalidate(indices)
        for index in indices:
            generation = self.photo_generation.get(index, 0) + 1
            self.photo_generation[index] = generation
            if index in readings:
                reading = readings[index]
                self.stage1_by_photo[index] = reading
                if reading.status == "ok" and reading.screen_type in self.templates and index not in exclusions:
                    template = self.templates[reading.screen_type]
                    self.active_template_by_photo[index] = (template.template_key, template.revision, generation)
            if index in previews:
                self.preview_panel_by_photo[index] = previews[index]
            if index in exclusions:
                self.excluded_photos[index] = exclusions[index]
        self.items.update((key, item) for key, item in items.items() if key[0] in indices)

    def run_pipeline(self, photo_indices: Sequence[int] | None = None) -> None:
        with self._lock:
            request = self._begin_read(self._indices(photo_indices), self.templates)
        self._read(request)

    def _read(self, request: _ReadRequest, *, assigned_key: str | None = None) -> None:
        try:
            readings, previews, exclusions, items, crop_errors = self._stage_read(request, assigned_key)
            self.commit_pipeline_output(request.token, stage1_by_photo=readings, preview_panel_by_photo=previews,
                                        excluded_photos=exclusions, items=items, crop_errors=crop_errors)
        finally:
            with self._lock:
                del self._in_flight[request.token]

    def _stage_read(self, request: _ReadRequest, assigned_key: str | None) -> tuple[
        dict[int, Stage1Result], dict[int, bytes], dict[int, str], dict[_ItemKey, ChunkReviewItem], dict[int, Exception],
    ]:
        photos = [self.batch.screens[i] for i in request.indices]
        try:
            results = list(self._stage1.extract_photos(photos, list(request.templates.values()))) if photos else []
        except Exception as exc:
            results = [Stage1Result(i, "", status="failed", error_reason=type(exc).__name__)
                       for i in range(len(photos))]
        results = [r for r in results if isinstance(r, Stage1Result)
                   and type(r.photo_index) is int and 0 <= r.photo_index < len(request.indices)]
        if assigned_key is not None and (
            len(results) != 1 or results[0].photo_index != 0 or results[0].status != "ok"
            or results[0].screen_type != assigned_key
        ):
            raise ControllerError("REASSIGN_FAILED", "사진이 선택한 템플릿과 일치하지 않습니다.")
        readings = {i: Stage1Result(i, "", status="failed", error_reason="MissingStage1Result")
                    for i in request.indices}
        previews = {}
        exclusions = {}
        crop_errors = {}
        pending = []
        for result in results:
            # Stage 1 numbers the submitted subset, while Stage 2 embeds the batch index in chunk IDs.
            index = request.indices[result.photo_index]
            photo = self.batch.screens[index]
            s1 = replace(result, photo_index=index)
            readings[index] = s1
            if s1.status == "unknown" or s1.screen_type == "unknown":
                exclusions[index] = _AUTO_UNKNOWN
                continue
            try:
                if s1.status == "discovery" and s1.lcd_box_ltrb is not None:
                    previews[index], _ = self._stage2.extract_lcd_panel(photo, s1)
                elif s1.status == "ok" and s1.screen_type in request.templates:
                    template = request.templates[s1.screen_type]
                    panel, _ = self._stage2.extract_lcd_panel(
                        photo, s1, panel_mode=template.panel_mode, canon_wh=(template.canon_w, template.canon_h),
                    )
                    fields = {field.field_key: field for field in template.fields}
                    values = s1.values_dict()
                    photo_chunks = [(chunk, fields[chunk.field_key], values.get(chunk.field_key, "").strip())
                                    for chunk in self._stage2.slice_chunks(photo, s1, template)]
                    pending.extend(photo_chunks)
                    previews[index] = panel
            except Exception as exc:
                crop_errors[index] = exc
                readings[index] = replace(s1, status="failed", error_reason=getattr(exc, "code", type(exc).__name__))
        return readings, previews, exclusions, self._review_chunks(pending), crop_errors

    def _review_chunks(
        self, pending: Sequence[tuple[FieldChunk, TemplateFieldSpec, str]],
    ) -> dict[_ItemKey, ChunkReviewItem]:
        items = {}
        valid_chunks = []
        for chunk, field, raw in pending:
            valid = bool(raw and (not field.export_csv or _bounded_decimal(raw))
                         and re.fullmatch(field.format_regex, raw))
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
            try:
                verdicts = self._stage3.evaluate_sheets(sheets)
            except Exception:
                return items  # Keep previews and chunks available for manual review.
            if not isinstance(verdicts, Mapping):
                return items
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
            if not isinstance(template, TemplateSpec) or not _utf8_text(template.template_key):
                raise ControllerError("INVALID_TEMPLATE", "유효한 템플릿을 입력해 주세요.")
            previous = self.templates.get(template.template_key)
            if self._bound_device_id is not None and self._repo.get_device_id(self.serial_no) != self._bound_device_id:
                raise ControllerError("DEVICE_SERIAL_CHANGED", "세션 중 기기 일련번호가 변경되었습니다.")
            saved = self._repo.upsert_serial_template(self.serial_no, template)
            self.templates[saved.template_key] = saved
            if self._bound_device_id is None and hasattr(self._repo, "get_device_id"):
                self._bound_device_id = self._repo.get_device_id(self.serial_no)
            self.device = self._repo.lookup_for_exam(self.serial_no)[0]
            matched = {i for i, s1 in self.stage1_by_photo.items()
                       if i not in self.excluded_photos and s1.screen_type == saved.template_key}
            if photo_indices is None:
                # Keep reviews of other successfully matched screens intact.
                indices = tuple(i for i in indices if i in matched or i not in self.stage1_by_photo
                                or self.stage1_by_photo[i].status != "ok")
            if previous != saved:
                # A caution edit can change review eligibility within the same revision.
                self._invalidate(matched - set(indices))
                for index in matched:
                    self.active_template_by_photo.pop(index, None)
            request = self._begin_read(indices, self.templates)
        self._read(request)
        return saved

    def preview_lcd_panel(
        self, photo_index: int, panel_mode: Literal["mono_lcd", "tft_inner_white"] = "mono_lcd",
        canon_wh: tuple[int, int] = (640, 320),
    ) -> bytes:
        with self._lock:
            self._check_index(photo_index)
            reading = self.stage1_by_photo.get(photo_index)
            if reading is None or reading.lcd_box_ltrb is None:
                raise ControllerError("MISSING_LCD_BOX", "먼저 사진의 LCD 위치를 확인해 주세요.")
            panel, _ = self._stage2.extract_lcd_panel(
                self.batch.screens[photo_index], reading, panel_mode=panel_mode, canon_wh=canon_wh,
            )
            return panel

    def delete_template(self, template_key: str) -> bool:
        with self._lock:
            self._require_open()
            if not _utf8_text(template_key):
                raise ControllerError("TEMPLATE_NOT_FOUND", "등록된 화면 템플릿을 선택해 주세요.")
            assigned = {i: replace(s1, screen_type="", raw_values=(), status="discovery")
                        for i, s1 in self.stage1_by_photo.items() if s1.screen_type == template_key}
            previews = {i: self._stage2.extract_lcd_panel(self.batch.screens[i], s1)[0]
                        for i, s1 in assigned.items() if s1.lcd_box_ltrb is not None}
            try:
                self._repo.delete_serial_template(self.serial_no, template_key)
                deleted = True
            except B3Error as exc:
                if exc.code != "TEMPLATE_NOT_FOUND":
                    raise
                deleted = False
            if deleted or template_key in self.templates or assigned:
                self.templates.pop(template_key, None)
                self.issue_request_token()
                self._manual_excluded.difference_update(assigned)
                self._publish(set(assigned), assigned, previews, {}, {})
            return deleted

    def assign_template_and_reread(self, photo_index: int, template_key: str) -> list[ChunkReviewItem]:
        with self._lock:
            self._require_open()
            self._check_index(photo_index)
            if not _utf8_text(template_key) or template_key not in self.templates:
                raise ControllerError("TEMPLATE_NOT_FOUND", "등록된 화면 템플릿을 선택해 주세요.")
            if photo_index in self._manual_excluded:
                raise ControllerError("PHOTO_EXCLUDED", "수동으로 제외한 사진입니다.")
            request = self._begin_read((photo_index,), {template_key: self.templates[template_key]})
        self._read(request, assigned_key=template_key)
        return [item for item in self.active_items() if item.photo_index == photo_index]

    def exclude_photo(self, photo_index: int, reason: str) -> None:
        with self._lock:
            self._check_index(photo_index)
            if not _utf8_text(reason) or not reason.strip():
                raise ControllerError("MISSING_EXCLUDE_REASON", "제외 사유를 입력해 주세요.")
            self._require_open()
            self.request_token += 1
            self._latest_dispatched_token[photo_index] = self.request_token
            self.active_template_by_photo.pop(photo_index, None)
            self._drop_items({photo_index})
            self._manual_excluded.add(photo_index)
            self.excluded_photos[photo_index] = reason.strip()

    def active_items(self) -> list[ChunkReviewItem]:
        with self._lock:
            return sorted(
                (item for item in self.items.values()
                 if item.photo_index in self.active_template_by_photo
                 and self.active_template_by_photo[item.photo_index][:2] == (item.template_key, item.template_revision)),
                key=lambda item: (item.photo_index, item.export_order, item.field_key),
            )

    def confirm_all_auto(self) -> int:
        with self._lock:
            self._require_open()
            self.templates = {t.template_key: t for t in self._repo.list_serial_templates(self.serial_no)}
            self._invalidate({i for i, (key, revision, _) in self.active_template_by_photo.items()
                              if key not in self.templates or self.templates[key].revision != revision})
            fields = {(t.template_key, f.field_key): f for t in self.templates.values() for f in t.fields}
            count = 0
            # Export rules can change without a geometry revision. Re-read the
            # photo if its cached units or CSV columns would now be different.
            stale = set()
            for item in self.active_items():
                field = fields.get((item.template_key, item.field_key))
                if field is None or (item.convert, item.export_csv, item.export_order) != (
                    field.convert, field.export_csv, field.export_order
                ):
                    stale.add(item.photo_index)
            self._invalidate(stale)
            for item in self.active_items():
                key = (item.photo_index, item.template_revision, item.field_key)
                field = fields[(item.template_key, item.field_key)]
                if field.caution_count or not re.fullmatch(field.format_regex, item.final_value):
                    if item.status == "auto" or item.review_action == "auto_confirmed":
                        self.items[key] = replace(item, status="needs_check", review_action="pending")
                elif item.status == "auto" and item.review_action == "pending":
                    self.items[key] = replace(item, status="resolved", review_action="auto_confirmed")
                    count += 1
            return count

    def _field(
        self, index: int, field_key: str, revision: int | None, template_key: str | None, generation: int | None,
    ) -> tuple[_ItemKey, ChunkReviewItem]:
        self._require_open()
        self._check_index(index)
        active = self.active_template_by_photo.get(index)
        if not _utf8_text(field_key):
            raise ControllerError("FIELD_NOT_FOUND", "유효한 필드 키를 입력해 주세요.")
        if ((revision is not None and type(revision) is not int)
                or (generation is not None and type(generation) is not int)
                or (template_key is not None and not _utf8_text(template_key))
                or (index in self.photo_generation and index not in self.stage1_by_photo)):
            raise ControllerError("STALE_REVIEW_ITEM", "이전 판독 결과의 필드입니다.")
        for position, expected in enumerate((template_key, revision, generation)):
            if expected is not None and (active is None or expected != active[position]):
                raise ControllerError("STALE_REVIEW_ITEM", "이전 판독 결과의 필드입니다.")
        if active is not None:
            key = (index, active[1], field_key)
            if key in self.items and self.items[key].template_key == active[0]:
                return key, self.items[key]
        raise ControllerError("FIELD_NOT_FOUND", "현재 템플릿의 판독 필드를 찾을 수 없습니다.")

    def _format_field(self, item: ChunkReviewItem, value: str) -> str:
        if not _bounded_decimal(value):
            raise ControllerError("INVALID_FIELD_VALUE", "내보낼 수 있는 숫자를 입력해 주세요.")
        try:
            return self._exporter.format_value(value, item.convert)
        except Exception as exc:
            raise ControllerError("INVALID_FIELD_VALUE", "판독값을 변환할 수 없습니다.") from exc

    def approve_field(
        self, photo_index: int, field_key: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            if item.export_csv:
                self._format_field(item, item.final_value)
            if item.review_action in ("edited", "auto_confirmed", "force_approved"):
                return item
            self.items[key] = replace(item, status="resolved", exclude_reason="",
                                      review_action="auto_confirmed" if item.status == "auto" else "force_approved")
            return self.items[key]

    def edit_field(
        self, photo_index: int, field_key: str, new_value: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            template = self.templates.get(item.template_key)
            field = next((f for f in template.fields if f.field_key == field_key), None) if template else None
            if field is None or template.revision != item.template_revision:
                raise ControllerError("STALE_REVIEW_ITEM", "이전 판독 결과의 필드입니다.")
            if not _utf8_text(new_value):
                raise ControllerError("INVALID_FIELD_VALUE", "유효한 판독값을 입력해 주세요.")
            value = new_value.strip()
            if item.export_csv:
                self._format_field(item, value)
            if not value or not re.fullmatch(field.format_regex, value):
                raise ControllerError("INVALID_FIELD_VALUE", "필드 형식에 맞는 값을 입력해 주세요.")
            self.items[key] = replace(item, final_value=value, status="resolved", review_action="edited",
                                      exclude_reason="")
            return self.items[key]

    def exclude_field(
        self, photo_index: int, field_key: str, reason: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            if not _utf8_text(reason) or not reason.strip():
                raise ControllerError("MISSING_EXCLUDE_REASON", "제외 사유를 입력해 주세요.")
            self.items[key] = replace(item, status="resolved", review_action="excluded", exclude_reason=reason.strip())
            return self.items[key]

    def can_finalize(self) -> bool:
        with self._lock:
            if self.in_flight_photos:
                return False
            active = self.active_items()
            covered = {item.photo_index for item in active}
            for i in range(len(self.batch.screens)):
                if i not in self.excluded_photos and (
                    i not in covered or i not in self.stage1_by_photo or self.stage1_by_photo[i].status != "ok"
                ):
                    return False
            return (all(item.review_action != "pending" for item in active)
                    and any(item.export_csv and item.review_action != "excluded" for item in active))

    def _commit_review(
        self, exam_date: str | None, encoding: str, prev_exam_override: str | None, pending_device: DeviceRecord | None,
    ) -> tuple[int, ExportRow]:
        if not self.can_finalize():
            raise ControllerError("UNCONFIRMED_VALUES", "미확정 필드가 남아 있어 내보낼 수 없습니다.")
        day = _normalized_day(exam_date or self.batch.inferred_exam_date)
        if day is None:
            raise ControllerError("INVALID_EXAM_DATE", "유효한 검사 날짜를 입력해 주세요.")
        active = self.active_items()
        values = tuple(self._format_field(item, item.final_value) for item in active
                       if item.export_csv and item.review_action != "excluded")
        record = pending_device or self._repo.get_by_serial(self.serial_no)
        row = ExportRow(self.batch.photo_first, self.serial_no, record, values,
                        prev_exam_override if pending_device is None else None)
        try:
            _check_row_encoding(row, encoding)
        except ControllerError:
            # An already exported UUID can also be replayed against its historical metadata.
            if not any(log.session_uuid == self.session_uuid.strip()
                       for log in self._repo.list_lcd_exam_summaries(self.serial_no)):
                raise
        log_id, previous, record = self._repo.finalize_lcd_exam(
            session_uuid=self.session_uuid, serial_no=self.serial_no, exam_date=day,
            photo_first=self.batch.photo_first, formatted_values=values,
            sha256_by_name=self.batch.sha256_by_name, chunks=active, expected_device_id=self._bound_device_id,
            export_last_exam_date_override=prev_exam_override,
        )
        return log_id, replace(row, record=replace(record, last_exam_date=previous), prev_exam_override=None)

    def finalize_exam(
        self, destination: str | Path | None = None, *, output_dir: str | Path | None = None,
        out_path: str | Path | None = None,
        exam_date: str | None = None, fmt: Literal["csv", "txt"] = "csv",
        encoding: Literal["utf-8-sig", "cp949"] = "utf-8-sig", prev_exam_override: str | None = None,
    ) -> Path | ExportResult:
        """Write both formats for a directory. Explicit out_path and output_dir disambiguate new paths."""
        with self._lock:
            if sum(path is not None for path in (destination, out_path, output_dir)) != 1:
                raise ValueError("Supply one output path or output directory.")
            if destination is not None:
                target = Path(destination)
                if target.is_dir() or (not target.suffix and not target.exists()):
                    output_dir = target
                else:
                    out_path = target
            read_pending = getattr(self._repo, "get_pending_lcd_exam_snapshot", None)
            overrides = {} if prev_exam_override is None else {"export_last_exam_date_override": prev_exam_override}
            pending = read_pending(self.serial_no, self.session_uuid, **overrides) if read_pending else None
            if (pending is not None and self._resume_without_photos and len(self.batch.screens) == 0
                    and not self.in_flight_photos):
                log_id, device, _, _, values, _ = pending
                photo_first = self._repo.get_lcd_exam_photo_first(log_id)
                self._snapshot = log_id, ExportRow(photo_first, device.serial_no, device, tuple(values.values()))
            elif self._snapshot is None or pending is not None:
                if pending is not None and self._snapshot is not None and exam_date is None:
                    exam_date = pending[2]
                self._snapshot = self._commit_review(
                    exam_date, encoding, prev_exam_override, pending[1] if pending else None,
                )
            log_id, row = self._snapshot
            _check_row_encoding(row, encoding)
            if output_dir is not None:
                directory = Path(output_dir)
                csv = self._exporter.export([row], directory / f"exam_{log_id}.csv", fmt="csv", encoding=encoding)
                txt = self._exporter.export([row], directory / f"exam_{log_id}.txt", fmt="txt", encoding=encoding)
                saved = ExportResult(log_id, csv, txt)
            else:
                saved = self._exporter.export([row], out_path, fmt=fmt, encoding=encoding)
            self._repo.mark_exam_exported(log_id)
            self.device = self._repo.get_by_serial(self.serial_no) or self.device
            return saved
