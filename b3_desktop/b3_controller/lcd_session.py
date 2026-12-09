"""One masked photo batch, from LCD discovery through reviewed export."""

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Literal

from b3_cropper.contracts import (
    B3Error, ChunkReviewItem, DeviceRecord, ExportRow, FieldChunk, MaskedBatch, PhotoReviewStatus,
    PhotoReviewStatusCode, ReviewMode, Stage1Result, TemplateFieldSpec, TemplateSpec, TileSheetBundle,
)

from .protocols import (
    Exporter, LcdDeviceRepository, PhotoMasker, Stage1Extractor, Stage2CpuProcessor, Stage3QualityGate,
)
from .service import ControllerError, _normalized_day, _utf8_text

_ItemKey = tuple[int, int, str]
_HUMAN_ACTIONS = ("edited", "force_approved", "excluded")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")
# Bound both the input and its exponent before fixed-point formatting can expand it.
_DECIMAL_LIMIT = 256


def _bounded_decimal(value: str) -> bool:
    if len(value) > _DECIMAL_LIMIT:
        return False
    match = _DECIMAL.fullmatch(value)
    return match is not None and abs(int(match[1] or 0)) <= _DECIMAL_LIMIT


def _matches_field_format(field: TemplateFieldSpec, value: str) -> bool:
    if not _utf8_text(value) or not value.strip():
        return False
    try:
        return re.fullmatch(field.format_regex, value) is not None
    except (re.error, TypeError):
        return False


def _same_export_rules(item: ChunkReviewItem, field: TemplateFieldSpec) -> bool:
    return (item.convert, item.export_csv, item.export_order) == (field.convert, field.export_csv, field.export_order)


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
        resume_without_photos: bool = False, review_mode: ReviewMode = "manual",
    ) -> None:
        if not _utf8_text(serial_no) or not serial_no.strip():
            raise ControllerError("INVALID_SERIAL", "기기 일련번호를 입력해 주세요.")
        if review_mode not in ("manual", "ai_assisted"):
            raise ControllerError("INVALID_REVIEW_MODE", "지원하지 않는 검수 모드입니다.")
        self.review_mode = review_mode
        self.serial_no = serial_no.strip()
        if session_uuid is not None and (
            type(session_uuid) is not str or not _utf8_text(session_uuid) or not session_uuid.strip()
        ):
            raise ControllerError("INVALID_SESSION_UUID", "유효한 검사 세션 ID를 입력해 주세요.")
        self.session_uuid = str(uuid.uuid4()) if session_uuid is None else session_uuid.strip()
        self._resume_without_photos = resume_without_photos and session_uuid is not None and not photo_paths
        if self._resume_without_photos:
            self.batch = MaskedBatch("", "", (), {})
        else:
            self.batch = masker.mask_photos(photo_paths, mask_preset_path)
        self._bound_device_id = repo.get_device_id(self.serial_no) if hasattr(repo, "get_device_id") else None
        self.device: DeviceRecord | None = repo.lookup_for_exam(self.serial_no)[0]
        self.templates = {t.template_key: t for t in repo.list_serial_templates(self.serial_no)}
        # An automatic background refresh must not change an open editor's base.
        self._editor_templates = self.templates.copy()
        self.request_token = 0
        self._external_request: tuple[int, dict[str, TemplateSpec]] | None = None
        self._latest_dispatched_token: dict[int, int] = {}
        self._in_flight: dict[int, _ReadRequest] = {}
        self.photo_generation: dict[int, int] = {}
        self.active_template_by_photo: dict[int, tuple[str, int, int]] = {}
        self.stage1_by_photo: dict[int, Stage1Result] = {}
        self.preview_panel_by_photo: dict[int, bytes] = {}
        self.excluded_photos: dict[int, str] = {}
        self.items: dict[_ItemKey, ChunkReviewItem] = {}
        self._review_history: list[ChunkReviewItem] = []
        self._direct_review: set[tuple[int, str, str]] = set()
        self._read_failures: dict[int, str] = {}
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
        self._draft_version: int | None = None
        self._stored_media: set[str] = set()
        self._draft_media_cache: dict[int, tuple[bytes, str]] = {}

    def _open_draft(self) -> bool:
        from .draft import restore_draft

        draft = self._repo.load_lcd_draft(self.serial_no, self.session_uuid)
        if draft is not None:
            version, payload, media = draft
            restore_draft(self, payload, media)
            self._draft_version = version
            self._stored_media.update(media)
            return True
        if self.batch.screens and not any(
            row.session_uuid == self.session_uuid.strip()
            for row in self._repo.list_lcd_exam_summaries(self.serial_no)
        ):
            self._draft_version = 0
            self._save_draft()
        return False

    def _draft_checkpoint(self) -> Callable[[], None] | None:
        """Snapshot mutable review metadata under the lock. Media bytes are immutable."""
        if self._draft_version is None:
            return None
        containers = [(current, current.copy()) for current in (
            self.active_template_by_photo, self.stage1_by_photo, self.preview_panel_by_photo, self.photo_generation,
            self.items, self.excluded_photos, self._manual_excluded, self._direct_review,
            self._read_failures, self._latest_dispatched_token,
        )]
        history = self._review_history.copy()
        # These objects are replaced wholesale. Keep the current read token and
        # cache, without copying blobs or reviving completed in-flight requests.
        state = dict(templates=self.templates, request_token=self.request_token,
                     _external_request=self._external_request, _draft_media_cache=self._draft_media_cache,
                     _bound_device_id=self._bound_device_id, device=self.device)

        def rollback():
            for current, previous in containers:
                current.clear()
                current.update(previous)
            self._review_history[:] = history
            vars(self).update(state)

        return rollback

    def _save_draft(self, rollback: Callable[[], None] | None = None) -> None:
        """Durably acknowledge mutations before returning success to the UI."""
        if self._draft_version is None:
            return
        from .draft import dump_draft

        try:
            payload, media = dump_draft(self)
            new_media = {key: value for key, value in media.items() if key not in self._stored_media}
            self._draft_version = self._repo.save_lcd_draft(
                self.serial_no, self.session_uuid, self._draft_version, payload, new_media,
            )
        except Exception:
            if rollback is not None:
                rollback()
            raise
        self._stored_media.update(new_media)

    def _require_open(self) -> None:
        if self._snapshot is not None:
            raise ControllerError("EXAM_ALREADY_FINALIZED", "이미 저장한 검사입니다.")

    def issue_request_token(self) -> int:
        with self._lock:
            self._require_open()
            self.request_token += 1
            self._latest_dispatched_token.clear()
            self._external_request = (self.request_token, self.templates.copy())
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
        return tuple(i for i in dict.fromkeys(targets) if i not in self._manual_excluded)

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

    def _replace_templates(self, templates: dict[str, TemplateSpec]) -> None:
        if templates == self.templates:
            return
        for index, (key, revision, _) in list(self.active_template_by_photo.items()):
            old = self.templates[key]
            new = templates.get(key)
            if old == new:
                continue
            self._latest_dispatched_token.pop(index, None)
            old_fields = {f.field_key: f for f in old.fields}
            new_fields = {f.field_key: f for f in new.fields} if new else {}
            if new is not None and old_fields.keys() != new_fields.keys():
                self._read_failures[index] = "템플릿 필드 구성이 변경되었습니다."
            same_panel = new is not None and (old.panel_mode, old.canon_w, old.canon_h, old.ref_flat_png) == (
                new.panel_mode, new.canon_w, new.canon_h, new.ref_flat_png,
            )
            if not same_panel:
                self.preview_panel_by_photo.pop(index, None)
            for name in old_fields.keys() | new_fields.keys():
                before, after = old_fields.get(name), new_fields.get(name)
                item = self.items.pop((index, revision, name), None)
                if (not same_panel or before is None or after is None
                        or (before.rel_box, before.convert, before.export_csv, before.export_order)
                        != (after.rel_box, after.convert, after.export_csv, after.export_order)):
                    self._direct_review.add((index, key, name))
                    if item is not None and item.review_action in _HUMAN_ACTIONS:
                        self._review_history.append(item)
                elif item is not None:
                    if after.caution_count and item.review_action == "auto_confirmed":
                        item = replace(item, status="needs_check", review_action="pending")
                    if item.review_action != "excluded" and not _matches_field_format(after, item.final_value):
                        if item.review_action in _HUMAN_ACTIONS:
                            self._review_history.append(item)
                        item = replace(item, status="needs_check", review_action="pending")
                        self._direct_review.add((index, key, name))
                    self.items[index, new.revision, name] = replace(item, template_revision=new.revision)
            self.photo_generation[index] += 1
            if new is None:
                del self.active_template_by_photo[index]
            else:
                self.active_template_by_photo[index] = (key, new.revision, self.photo_generation[index])
        self.templates = templates

    def _begin_read(self, indices: tuple[int, ...], templates: dict[str, TemplateSpec]) -> _ReadRequest:
        self._require_open()
        self._external_request = None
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
            checkpoint = self._draft_checkpoint()
            self._refresh_templates()
            request = self._in_flight.get(token)
            if request is None:
                if self._external_request is None or self._external_request[0] != token:
                    raise ControllerError("STALE_REQUEST_TOKEN", "이전 판독 요청의 결과입니다.")
                expected = self._external_request[1]
                self._external_request = None
                indices = set(stage1_by_photo) | set(preview_panel_by_photo) | set(excluded_photos)
                indices.update(key[0] for key in items)
                stale = {i for i, r in stage1_by_photo.items()
                         if expected.get(r.screen_type) != self.templates.get(r.screen_type)}
                stale.update(key[0] for key, item in items.items()
                             if expected.get(item.template_key) != self.templates.get(item.template_key))
                indices.difference_update(stale)
                if stale and not indices:
                    raise ControllerError("STALE_REQUEST_TOKEN", "판독에 사용한 템플릿이 변경되었습니다.")
            else:
                indices = {i for i in request.indices if self._latest_dispatched_token.get(i) == token}
                # A template save can also supersede a candidate before its first publication.
                for i, reading in stage1_by_photo.items():
                    if request.templates.get(reading.screen_type) != self.templates.get(reading.screen_type):
                        indices.discard(i)
                if request.indices and not indices:
                    raise ControllerError("STALE_REQUEST_TOKEN", "이전 판독 요청의 결과입니다.")
            self._require_open()
            reviewed = {item.photo_index for item in self.active_items() if item.review_action != "pending"}
            reviewed.update(i for i, key, _ in self._direct_review
                            if i in self.active_template_by_photo and self.active_template_by_photo[i][0] == key)
            failures = {}
            for i in indices & reviewed:
                reading = stage1_by_photo.get(i)
                template = self.templates.get(reading.screen_type) if reading else None
                if (reading is None or reading.status != "ok" or reading.screen_type == "unknown"
                        or template is None or i in excluded_photos or (crop_errors and i in crop_errors)):
                    detail = reading.error_reason if reading else ""
                    reason = "화면을 다시 판독하지 못했습니다."
                    failures[i] = f"{reason} ({detail})" if detail else reason
                else:
                    for field in template.fields:
                        item = items.get((i, template.revision, field.field_key))
                        if item is None or item.template_key != template.template_key or not item.chunk_png_bytes:
                            failures[i] = f"{field.field_key} 필드 이미지가 누락되었습니다."
                            break
            self._read_failures.update(failures)
            self._publish(indices - self._manual_excluded - failures.keys(), stage1_by_photo, preview_panel_by_photo,
                          excluded_photos, items)
            self._save_draft(checkpoint)
            for i, exc in (crop_errors or {}).items():
                if i in failures:
                    raise exc

    def _publish(
        self, indices: set[int], readings: Mapping[int, Stage1Result], previews: Mapping[int, bytes],
        exclusions: Mapping[int, str], items: Mapping[_ItemKey, ChunkReviewItem],
    ) -> None:
        previous_items = {key: item for key, item in self.items.items() if key[0] in indices}
        previous = {key: item for key, item in previous_items.items() if item.review_action in _HUMAN_ACTIONS}
        prior_templates = {i: self.active_template_by_photo[i][0] for i in indices if i in self.active_template_by_photo}
        replaced_photos = {i for i, _, _ in self._direct_review if i in indices and i not in prior_templates}
        self._invalidate(indices)
        for index in indices:
            self._read_failures.pop(index, None)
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
        for key, item in items.items():
            if key[0] not in indices:
                continue
            identity = (item.photo_index, item.template_key, item.field_key)
            if key[0] in replaced_photos or (key[0] in prior_templates and prior_templates[key[0]] != item.template_key):
                self._direct_review.add(identity)
            old = previous_items.get(key)
            if old is not None and old.template_key == item.template_key:
                if ((old.source_sha256, old.chunk_png_bytes, old.lcd_box_ltrb, old.rot_cw,
                     old.convert, old.export_csv, old.export_order)
                        != (item.source_sha256, item.chunk_png_bytes, item.lcd_box_ltrb, item.rot_cw,
                            item.convert, item.export_csv, item.export_order)):
                    self._direct_review.add(identity)
                elif key in previous and identity not in self._direct_review:
                    item = previous.pop(key)
            if identity in self._direct_review:
                item = replace(item, status="needs_check", review_action="pending")
            self.items[key] = item
        for old in previous.values():
            self._review_history.append(old)
            self._direct_review.add((old.photo_index, old.template_key, old.field_key))
        if self.review_mode == "ai_assisted":
            self._apply_auto_reviews(indices)

    def run_pipeline(self, photo_indices: Sequence[int] | None = None) -> None:
        with self._lock:
            self._refresh_templates()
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
            valid = _matches_field_format(field, raw) and (not field.export_csv or _bounded_decimal(raw))
            key = (chunk.photo_index, chunk.template_revision, chunk.field_key)
            diagnostic = chunk.diag_png_bytes
            if diagnostic is None:
                diagnostic = self._render_diag_png(chunk.chunk_png_bytes)
            items[key] = ChunkReviewItem(
                photo_index=chunk.photo_index, template_key=chunk.template_key,
                template_revision=chunk.template_revision, field_key=chunk.field_key,
                source_sha256=chunk.source_sha256, lcd_box_ltrb=chunk.lcd_box_ltrb, rot_cw=chunk.rot_cw,
                chunk_png_bytes=chunk.chunk_png_bytes, diag_png_bytes=diagnostic,
                ai_raw_value=raw, final_value=raw, convert=field.convert, export_csv=field.export_csv,
                export_order=field.export_order, gate_verdict="unverified" if valid else "fail_format",
                priority_score=1.0 + chunk.midtone_anomaly_score,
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
                                         status="auto" if auto else "needs_check",
                                         priority_score=(0.0 if auto else 1.0) + chunk.midtone_anomaly_score)
        return items

    def template_for_edit(self, template_key: str) -> TemplateSpec | None:
        """Start a new edit from the current persisted definition."""
        with self._lock:
            self._require_open()
            self._refresh_templates()
            current = self.templates.get(template_key)
            if current is None:
                self._editor_templates.pop(template_key, None)
            else:
                self._editor_templates[template_key] = current
            return current

    def save_template_and_reread(
        self, template: TemplateSpec, *, photo_indices: Sequence[int] | None = None,
        expected_template: TemplateSpec | None = None,
    ) -> TemplateSpec:
        with self._lock:
            self._require_open()
            indices = self._indices(photo_indices)
            if not isinstance(template, TemplateSpec) or not _utf8_text(template.template_key):
                raise ControllerError("INVALID_TEMPLATE", "유효한 템플릿을 입력해 주세요.")
            previous = self.templates.get(template.template_key)
            editor_base = expected_template or self._editor_templates.get(template.template_key)
            if self._bound_device_id is not None and self._repo.get_device_id(self.serial_no) != self._bound_device_id:
                raise ControllerError("DEVICE_SERIAL_CHANGED", "세션 중 기기 일련번호가 변경되었습니다.")
            saved = self._repo.upsert_serial_template(self.serial_no, template,
                                                      expected_template=editor_base, expect_new=editor_base is None)
            self._editor_templates[saved.template_key] = saved
            checkpoint = self._draft_checkpoint()
            self._replace_templates({**self.templates, saved.template_key: saved})
            if self._bound_device_id is None and hasattr(self._repo, "get_device_id"):
                self._bound_device_id = self._repo.get_device_id(self.serial_no)
            self.device = self._repo.lookup_for_exam(self.serial_no)[0]
            matched = {i for i, s1 in self.stage1_by_photo.items()
                       if i not in self._manual_excluded and s1.screen_type == saved.template_key}
            if photo_indices is None:
                # Unassigned photos can now match the newly registered template.
                indices = tuple(i for i in indices if i in matched or i not in self.active_template_by_photo)
            if previous != saved:
                self._save_draft(checkpoint)
            request = self._begin_read(indices, self.templates)
        self._read(request)
        return saved

    def capture_review_pixels(self, photo: str, screen: str, field: str) -> dict:
        """Reader-side evidence provider. Never accepts panel bytes or geometry from the UI."""
        with self._lock:
            indices = [i for i, image in enumerate(self.batch.screens) if image.source_sha256 == photo]
            if len(indices) != 1:
                raise ControllerError("INVALID_SAMPLE_SOURCE", "Select a unique original photo")
            i, = indices
            reading = self.stage1_by_photo.get(i)
            template = self.templates.get(screen)
            if reading is None or reading.screen_type != screen or template is None:
                raise ControllerError("INVALID_SAMPLE_SOURCE", "Reload the photos and their confirmed template")
            capture = getattr(self._stage2, "capture_review_pixels", None)
            if capture is None:
                raise ControllerError("INVALID_SAMPLE_SOURCE", "Reader cannot reproduce source-bound evidence")
            return capture(self.batch.screens[i], reading, template, field)

    def preview_lcd_panel(
        self, photo_index: int, panel_mode: Literal["mono_lcd", "tft_inner_white"] = "mono_lcd",
        canon_wh: tuple[int, int] = (640, 320),
    ) -> bytes:
        with self._lock:
            self._check_index(photo_index)
            reading = self.stage1_by_photo.get(photo_index)
            if reading is not None and reading.lcd_box_ltrb is None and (
                reading.status in ("unknown", "discovery")
                or (reading.status == "ok" and reading.screen_type not in self.templates)
            ):
                return self.batch.screens[photo_index].clean_png_bytes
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
                        for i, s1 in self.stage1_by_photo.items()
                        if s1.screen_type == template_key and i not in self._manual_excluded}
            previews = {i: self._stage2.extract_lcd_panel(self.batch.screens[i], s1)[0]
                        for i, s1 in assigned.items() if s1.lcd_box_ltrb is not None}
            try:
                base = self._editor_templates.get(template_key, self.templates.get(template_key))
                self._repo.delete_serial_template(self.serial_no, template_key,
                                                  expected_template=base, expect_absent=base is None)
                deleted = True
            except B3Error as exc:
                if exc.code != "TEMPLATE_NOT_FOUND":
                    raise
                deleted = False
            if deleted or template_key in self.templates or assigned:
                self._editor_templates.pop(template_key, None)
                checkpoint = self._draft_checkpoint()
                self.request_token += 1
                self._replace_templates({key: t for key, t in self.templates.items() if key != template_key})
                for index in assigned:
                    self._latest_dispatched_token.pop(index, None)
                self._publish(set(assigned), assigned, previews, {}, {})
                self._save_draft(checkpoint)
            return deleted

    def assign_template_and_reread(self, photo_index: int, template_key: str) -> list[ChunkReviewItem]:
        with self._lock:
            self._require_open()
            self._refresh_templates()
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
            self._require_idle_photo(photo_index)
            checkpoint = self._draft_checkpoint()
            self.request_token += 1
            self._latest_dispatched_token[photo_index] = self.request_token
            self._review_history.extend(item for item in self.active_items()
                                        if item.photo_index == photo_index and item.review_action in _HUMAN_ACTIONS)
            self.active_template_by_photo.pop(photo_index, None)
            self._read_failures.pop(photo_index, None)
            self._drop_items({photo_index})
            self._manual_excluded.add(photo_index)
            self.excluded_photos[photo_index] = reason.strip()
            self._save_draft(checkpoint)

    def active_items(self) -> list[ChunkReviewItem]:
        with self._lock:
            return sorted(
                (item for item in self.items.values()
                 if item.photo_index in self.active_template_by_photo
                 and self.active_template_by_photo[item.photo_index][:2] == (item.template_key, item.template_revision)),
                key=lambda item: (item.photo_index, item.export_order, item.field_key),
            )

    def review_items_by_priority(self) -> list[ChunkReviewItem]:
        return sorted(self.active_items(), key=lambda item: (
            -item.priority_score, item.photo_index, item.export_order, item.field_key,
        ))

    def superseded_reviews(self) -> tuple[ChunkReviewItem, ...]:
        """Human evidence retained separately from currently exportable readings."""
        with self._lock:
            return tuple(self._review_history)

    def _auto_review_allowed(self, item: ChunkReviewItem, field: TemplateFieldSpec) -> bool:
        return (self.review_mode == "ai_assisted" and item.gate_verdict == "pass" and field.caution_count == 0
                and (item.photo_index, item.template_key, item.field_key) not in self._direct_review
                and item.final_value == item.ai_raw_value and _same_export_rules(item, field))

    def _apply_auto_reviews(self, indices: set[int]) -> int:
        fields = {(t.template_key, f.field_key): f for t in self.templates.values() for f in t.fields}
        count = 0
        for item in self.active_items():
            if item.photo_index not in indices:
                continue
            candidate = item.review_action == "pending" and item.status == "auto"
            if not candidate and item.review_action != "auto_confirmed":
                continue
            key = (item.photo_index, item.template_revision, item.field_key)
            field = fields.get((item.template_key, item.field_key))
            if (field is None or not self._auto_review_allowed(item, field)
                    or self._review_value_problem(item, field, item.final_value)):
                self.items[key] = replace(item, status="needs_check", review_action="pending")
            elif candidate:
                self.items[key] = replace(item, status="resolved", review_action="auto_confirmed")
                count += 1
        return count

    def confirm_all_auto(self) -> int:
        with self._lock:
            self._require_open()
            if self.review_mode == "manual":
                return 0
            busy = self.in_flight_photos
            if busy:
                self._require_idle_photo(min(busy))
            checkpoint = self._draft_checkpoint()
            self._refresh_templates()
            count = self._apply_auto_reviews(set(self.active_template_by_photo))
            self._save_draft(checkpoint)
            return count

    def _require_idle_photo(self, index: int) -> None:
        if self._latest_dispatched_token.get(index) in self._in_flight:
            raise ControllerError("PHOTO_READ_IN_PROGRESS", f"사진 {index + 1}번의 판독이 끝난 뒤 검수해 주세요.")

    def _refresh_templates(self) -> None:
        self._replace_templates({t.template_key: t for t in self._repo.list_serial_templates(self.serial_no)})

    def _field(
        self, index: int, field_key: str, revision: int | None, template_key: str | None, generation: int | None,
    ) -> tuple[_ItemKey, ChunkReviewItem]:
        self._require_open()
        self._check_index(index)
        self._require_idle_photo(index)
        self._refresh_templates()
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
            item = self.items.get(key)
            if item is not None and item.template_key == active[0]:
                template = self.templates.get(active[0])
                field = next((f for f in template.fields if f.field_key == field_key), None) if template else None
                if (field is None or template.revision != active[1] or not _same_export_rules(item, field)
                        or self.photo_generation.get(index) != active[2]):
                    raise ControllerError("STALE_REVIEW_ITEM", f"사진 {index + 1}번을 현재 템플릿으로 다시 판독해 주세요.")
                return key, item
            if (index, active[0], field_key) in self._direct_review:
                raise ControllerError("STALE_REVIEW_ITEM", "필드 설정이 변경되었습니다. 다시 판독해 주세요.")
        raise ControllerError("FIELD_NOT_FOUND", "현재 템플릿의 판독 필드를 찾을 수 없습니다.")

    def _format_field(self, item: ChunkReviewItem, value: str) -> str:
        if not _bounded_decimal(value):
            raise ControllerError("INVALID_FIELD_VALUE", "내보낼 수 있는 숫자를 입력해 주세요.")
        try:
            formatted = self._exporter.format_value(value, item.convert)
        except Exception as exc:
            raise ControllerError("INVALID_FIELD_VALUE", "판독값을 변환할 수 없습니다.") from exc
        if not _utf8_text(formatted) or not formatted.strip():
            raise ControllerError("INVALID_FIELD_VALUE", "변환된 CSV 값이 비어 있거나 올바르지 않습니다.")
        return formatted

    def _review_value_problem(self, item: ChunkReviewItem, field: TemplateFieldSpec, value: str) -> str:
        if not _matches_field_format(field, value):
            return "필드 형식에 맞는 판독값을 입력해 주세요."
        if field.export_csv:
            try:
                self._format_field(item, value)
            except ControllerError as exc:
                return str(exc)
        return ""

    def _validate_review_value(self, item: ChunkReviewItem, field: TemplateFieldSpec, value: str) -> None:
        problem = self._review_value_problem(item, field, value)
        if problem:
            raise ControllerError("INVALID_FIELD_VALUE", f"사진 {item.photo_index + 1}번 {field.field_key}: {problem}")

    def approve_field(
        self, photo_index: int, field_key: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            checkpoint = self._draft_checkpoint()
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            field = next(f for f in self.templates[item.template_key].fields if f.field_key == field_key)
            self._validate_review_value(item, field, item.final_value)
            if item.review_action in ("edited", "force_approved"):
                return item
            self._direct_review.discard((photo_index, item.template_key, field_key))
            self.items[key] = replace(item, status="resolved", exclude_reason="", review_action="force_approved")
            self._save_draft(checkpoint)
            return self.items[key]

    def edit_field(
        self, photo_index: int, field_key: str, new_value: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            checkpoint = self._draft_checkpoint()
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            template = self.templates.get(item.template_key)
            field = next((f for f in template.fields if f.field_key == field_key), None) if template else None
            if field is None or template.revision != item.template_revision:
                raise ControllerError("STALE_REVIEW_ITEM", "이전 판독 결과의 필드입니다.")
            if not _utf8_text(new_value):
                raise ControllerError("INVALID_FIELD_VALUE", "유효한 판독값을 입력해 주세요.")
            value = new_value.strip()
            self._validate_review_value(item, field, value)
            self._direct_review.discard((photo_index, item.template_key, field_key))
            self.items[key] = replace(item, final_value=value, status="resolved", review_action="edited",
                                      exclude_reason="")
            self._save_draft(checkpoint)
            return self.items[key]

    def exclude_field(
        self, photo_index: int, field_key: str, reason: str, *, template_revision: int | None = None,
        expected_template_key: str | None = None, expected_generation: int | None = None,
    ) -> ChunkReviewItem:
        with self._lock:
            checkpoint = self._draft_checkpoint()
            key, item = self._field(photo_index, field_key, template_revision, expected_template_key, expected_generation)
            if not _utf8_text(reason) or not reason.strip():
                raise ControllerError("MISSING_EXCLUDE_REASON", "제외 사유를 입력해 주세요.")
            self._direct_review.discard((photo_index, item.template_key, field_key))
            self.items[key] = replace(item, status="resolved", review_action="excluded", exclude_reason=reason.strip())
            self._save_draft(checkpoint)
            return self.items[key]

    def _field_review_problem(self, field: TemplateFieldSpec, item: ChunkReviewItem | None) -> str:
        if item is None or not item.chunk_png_bytes:
            return "필드 이미지가 누락되었습니다. 사진을 다시 판독해 주세요."
        if (item.photo_index, item.template_key, item.field_key) in self._direct_review:
            return "새 필드 이미지를 직접 검수해 주세요."
        if not _same_export_rules(item, field):
            return "내보내기 설정이 변경되었습니다. 사진을 다시 판독해 주세요."
        if item.review_action == "excluded":
            if field.export_csv:
                return "CSV 필드의 값을 확정하거나 사진 전체를 제외해 주세요."
            if not _utf8_text(item.exclude_reason) or not item.exclude_reason.strip():
                return "필드 제외 사유를 입력해 주세요."
            return ""
        if item.review_action == "auto_confirmed" and not self._auto_review_allowed(item, field):
            return "이 필드는 직접 검수해 주세요."
        problem = self._review_value_problem(item, field, item.final_value)
        if problem:
            return problem
        if item.review_action not in ("edited", "force_approved", "auto_confirmed") or item.status != "resolved":
            return "판독값을 확인하고 승인해 주세요."
        return ""

    def _photo_review_status(
        self, index: int, busy: set[int], items: Mapping[str, ChunkReviewItem],
    ) -> PhotoReviewStatus:
        def result(status: PhotoReviewStatusCode, reason: str, keys: Sequence[str] = ()) -> PhotoReviewStatus:
            return {"photo_index": index, "status": status, "field_keys": list(keys), "reason": reason}

        if index in self._manual_excluded:
            return result("excluded", self.excluded_photos[index])
        if index in busy:
            return result("reading", "판독 중입니다.")
        if index in self._read_failures:
            return result("failed", f"{self._read_failures[index]} 이전 검수 기록을 보관했습니다. 다시 판독해 주세요.")
        reading = self.stage1_by_photo.get(index)
        if reading is None:
            return result("unread", "사진을 판독해 주세요.")
        if reading.status == "failed":
            reason = f" ({reading.error_reason})" if reading.error_reason else ""
            return result("failed", f"판독에 실패했습니다{reason}. 이 사진을 다시 판독해 주세요.")
        template = self.templates.get(reading.screen_type)
        if reading.status in ("unknown", "discovery") or reading.screen_type == "unknown" or template is None:
            return result("needs_template", "화면 템플릿을 등록하거나 선택한 뒤 다시 판독해 주세요.")
        active = self.active_template_by_photo.get(index)
        if (reading.status != "ok" or active is None
                or active != (template.template_key, template.revision, self.photo_generation.get(index))):
            return result("failed", "현재 템플릿의 판독 결과가 없습니다. 다시 판독해 주세요.")

        problems = {}
        expected = {field.field_key for field in template.fields}
        for field in template.fields:
            problem = self._field_review_problem(field, items.get(field.field_key))
            if problem:
                problems[field.field_key] = problem
        for key in sorted(items.keys() - expected):
            problems[key] = "현재 템플릿에 없는 필드입니다. 사진을 다시 판독해 주세요."
        reasons = [f"{key}: {problem}" for key, problem in problems.items()]
        if not any(field.export_csv for field in template.fields):
            reasons.append("CSV 필드가 없습니다. 템플릿에 내보낼 필드를 지정하거나 사진을 제외해 주세요.")
        if reasons:
            return result("needs_review", " ".join(reasons), list(problems))
        return result("ready", "CSV 판독값을 모두 확정했습니다.")

    def photo_review_statuses(self) -> list[PhotoReviewStatus]:
        """Return one row per original photo, with the field keys that still block export."""
        with self._lock:
            if self._snapshot is None:
                self._refresh_templates()
            return self._current_statuses()

    def _current_statuses(self) -> list[PhotoReviewStatus]:
        busy = self.in_flight_photos
        by_photo: dict[int, dict[str, ChunkReviewItem]] = {}
        for item in self.active_items():
            by_photo.setdefault(item.photo_index, {})[item.field_key] = item
        return [self._photo_review_status(i, busy, by_photo.get(i, {})) for i in range(len(self.batch.screens))]

    @staticmethod
    def _finalization_problem(statuses: list[PhotoReviewStatus]) -> str:
        if not statuses:
            return "내보낼 사진을 추가해 주세요."
        problems = [f"사진 {row['photo_index'] + 1}번: {row['reason']}" for row in statuses
                    if row['status'] not in ("excluded", "ready")]
        if problems:
            return "\n".join(problems)
        if all(row['status'] == "excluded" for row in statuses):
            numbers = ", ".join(str(row['photo_index'] + 1) for row in statuses)
            return f"사진 {numbers}번이 모두 제외되어 내보낼 CSV 값이 없습니다."
        return ""

    def can_finalize(self) -> bool:
        return not self._finalization_problem(self.photo_review_statuses())

    def _commit_review(
        self, exam_date: str | None, encoding: str, prev_exam_override: str | None, pending_device: DeviceRecord | None,
    ) -> tuple[int, ExportRow]:
        # Validate the exact reviewed definition. The repository compares it with
        # the live definition and device identity inside the commit transaction.
        problem = self._finalization_problem(self._current_statuses())
        if problem:
            raise ControllerError("UNCONFIRMED_VALUES", problem)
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
            draft_version=self._draft_version, review_mode=self.review_mode,
            excluded_photos=dict(self.excluded_photos), expected_templates=tuple(self.templates.values()),
            superseded_reviews=self.superseded_reviews(),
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
            frozen_retry = self._resume_without_photos and not self.batch.screens
            if (pending is not None and self._draft_version is None and self.batch.screens
                    and not self.photo_generation and not self._manual_excluded):
                names, hashes = pending[3], pending[5]
                frozen_retry = list(self.batch.sha256_by_name.items()) == list(zip(names, hashes))
            if pending is not None and frozen_retry and not self.in_flight_photos:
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
