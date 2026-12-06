"""Versioned LCD review drafts. JSON holds metadata and SHA-256 references to media."""

import hashlib
import json
import math
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import lru_cache
from types import UnionType
from typing import Literal, get_args, get_origin, get_type_hints

from b3_cropper.contracts import B3Error, ChunkReviewItem, MaskedBatch, ReviewMode, Stage1Result, TemplateSpec


@dataclass(frozen=True)
class _Draft:
    version: Literal[1]
    serial_no: str
    session_uuid: str
    batch: MaskedBatch
    templates: dict[str, TemplateSpec]
    stage1_by_photo: dict[int, Stage1Result]
    preview_panel_by_photo: dict[int, bytes]
    photo_generation: dict[int, int]
    active_template_by_photo: dict[int, tuple[str, int, int]]
    items: tuple[ChunkReviewItem, ...]
    excluded_photos: dict[int, str]
    manual_excluded: tuple[int, ...]
    review_mode: ReviewMode
    bound_device_id: int | None
    request_token: int
    review_history: tuple[ChunkReviewItem, ...]
    direct_review: tuple[tuple[int, str, str], ...]
    read_failures: dict[int, str]


class _MediaWriter:
    def __init__(self, previous: dict[int, tuple[bytes, str]]) -> None:
        self.previous = previous
        self.current: dict[int, tuple[bytes, str]] = {}
        self.blobs: dict[str, bytes] = {}

    def reference(self, data: bytes) -> str:
        identity = id(data)
        cached = self.current.get(identity) or self.previous.get(identity)
        if cached is None or cached[0] is not data:
            cached = (data, hashlib.sha256(data).hexdigest())
        self.current[identity] = cached
        self.blobs.setdefault(cached[1], data)
        return cached[1]

    def encode(self, value):
        if isinstance(value, bytes):
            return self.reference(value)
        if is_dataclass(value):
            return {f.name: self.encode(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, dict):
            return {key: self.encode(entry) for key, entry in value.items()}
        if isinstance(value, tuple):
            return [self.encode(entry) for entry in value]
        return value


def dump_draft(session) -> tuple[str, dict[str, bytes]]:
    """Return all referenced media, so retrying a failed persistence attempt is safe."""
    with session._lock:
        draft = _Draft(
            version=1, serial_no=session.serial_no, session_uuid=session.session_uuid,
            batch=session.batch, templates=session.templates, stage1_by_photo=session.stage1_by_photo,
            preview_panel_by_photo=session.preview_panel_by_photo, photo_generation=session.photo_generation,
            active_template_by_photo=session.active_template_by_photo, items=tuple(session.active_items()),
            excluded_photos=session.excluded_photos, manual_excluded=tuple(sorted(session._manual_excluded)),
            review_mode=session.review_mode, bound_device_id=session._bound_device_id,
            request_token=session.request_token, review_history=tuple(session._review_history),
            direct_review=tuple(sorted(session._direct_review)), read_failures=session._read_failures,
        )
        writer = _MediaWriter(getattr(session, '_draft_media_cache', {}))
        payload = json.dumps(writer.encode(draft), separators=(',', ':'), allow_nan=False)
        # Keep references to immutable bytes only while they belong to the latest snapshot.
        session._draft_media_cache = writer.current
        return payload, writer.blobs


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return result


@lru_cache(maxsize=None)
def _field_types(cls):
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls)}


class _Reader:
    """Decode according to the local contract types. The payload cannot select a class."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = blobs
        self.verified: dict[str, bytes] = {}

    def media(self, digest: str) -> bytes:
        if type(digest) is not str or len(digest) != 64:
            raise ValueError('Invalid media reference')
        if digest not in self.verified:
            data = self.blobs[digest]
            if type(data) is not bytes or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError('Damaged draft media')
            self.verified[digest] = data
        return self.verified[digest]

    def decode(self, kind, value):
        origin = get_origin(kind)
        args = get_args(kind)
        if kind is bytes:
            return self.media(value)
        if origin is UnionType and len(args) == 2 and type(None) in args:
            inner = next(arg for arg in args if arg is not type(None))
            return None if value is None else self.decode(inner, value)
        if origin is Literal:
            if any(type(value) is type(option) and value == option for option in args):
                return value
        elif origin is tuple and type(value) is list:
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(self.decode(args[0], entry) for entry in value)
            if len(value) == len(args):
                return tuple(self.decode(t, entry) for t, entry in zip(args, value))
        elif origin is dict and type(value) is dict:
            key_type, entry_type = args
            result = {}
            for key, entry in value.items():
                if key_type is int:
                    index = int(key)
                    if str(index) != key:
                        raise ValueError('Invalid integer key')
                    key = index
                result[key] = self.decode(entry_type, entry)
            return result
        elif is_dataclass(kind) and type(value) is dict:
            schema = _field_types(kind)
            if kind is ChunkReviewItem and 'priority_score' not in value:
                value = dict(value, priority_score=ChunkReviewItem.priority_score)
            if schema.keys() == value.keys():
                return kind(**{key: self.decode(t, value[key]) for key, t in schema.items()})
        elif kind is float and type(value) in (float, int) and math.isfinite(value):
            return float(value)
        elif kind in (str, int, bool) and type(value) is kind:
            return value
        raise ValueError(f'Invalid draft value for {kind}')


def _review_state(draft: _Draft) -> dict:
    count = len(draft.batch.screens)
    manual = set(draft.manual_excluded)
    indices = set(draft.stage1_by_photo) | set(draft.preview_panel_by_photo) | set(draft.photo_generation)
    indices.update(draft.active_template_by_photo)
    indices.update(draft.excluded_photos)
    indices.update(draft.read_failures)
    indices.update(i for i, _, _ in draft.direct_review)
    indices.update(item.photo_index for item in draft.review_history)
    if any(item.review_action not in ('edited', 'force_approved', 'excluded') for item in draft.review_history):
        raise ValueError('Invalid historical review')
    if any(not 0 <= i < count for i in indices) or not manual.issubset(draft.excluded_photos):
        raise ValueError('Invalid photo reference')
    if len(manual) != len(draft.manual_excluded) or any(not draft.excluded_photos[i].strip() for i in manual):
        raise ValueError('Invalid manual exclusion')
    if draft.request_token < 0 or any(n < 0 for n in draft.photo_generation.values()):
        raise ValueError('Invalid draft counter')
    if any(key != template.template_key for key, template in draft.templates.items()):
        raise ValueError('Invalid template key')

    for i, reading in draft.stage1_by_photo.items():
        if reading.photo_index != i:
            raise ValueError('Invalid stage 1 photo index')

    for i, (key, revision, generation) in draft.active_template_by_photo.items():
        reading = draft.stage1_by_photo.get(i)
        if (reading is None or reading.status != 'ok' or reading.screen_type != key
                or draft.photo_generation.get(i) != generation or i in draft.excluded_photos):
            raise ValueError('Inconsistent active review')
        template = draft.templates.get(key)
        if template is None or template.revision != revision:
            raise ValueError('Missing review template')

    field_specs = {(key, field.field_key): field for key, template in draft.templates.items()
                   for field in template.fields}
    items = {}
    for item in draft.items:
        i = item.photo_index
        active = draft.active_template_by_photo.get(i)
        if active is None or active[:2] != (item.template_key, item.template_revision):
            raise ValueError('Review item has no matching active template')
        key = (i, item.template_revision, item.field_key)
        if key in items:
            raise ValueError('Duplicate review item')
        field = field_specs.get((item.template_key, item.field_key))
        if field is None or (field.convert, field.export_csv, field.export_order) != (
            item.convert, item.export_csv, item.export_order
        ):
            raise ValueError('Inconsistent review field')
        if item.review_action == 'auto_confirmed' and field.caution_count:
            item = replace(item, review_action='pending', status='needs_check')
        items[key] = item

    return dict(
        batch=draft.batch, templates=draft.templates, review_mode=draft.review_mode, request_token=draft.request_token,
        _review_history=list(draft.review_history), _direct_review=set(draft.direct_review),
        _read_failures=draft.read_failures,
        _bound_device_id=draft.bound_device_id, photo_generation=draft.photo_generation,
        stage1_by_photo=draft.stage1_by_photo, preview_panel_by_photo=draft.preview_panel_by_photo,
        active_template_by_photo=draft.active_template_by_photo, items=items, excluded_photos=draft.excluded_photos,
        _manual_excluded=manual, _resume_without_photos=False, _in_flight={}, _latest_dispatched_token={},
    )


def restore_draft(session, payload: str, blobs: dict[str, bytes]) -> None:
    """Validate a complete snapshot before publishing any of it to the session."""
    with session._lock:
        if session._in_flight:
            raise B3Error('PHOTO_READ_IN_PROGRESS', '판독 중에는 검사 초안을 복원할 수 없습니다.')
        try:
            reader = _Reader(blobs)
            data = json.loads(payload, object_pairs_hook=_unique_object)
            if isinstance(data, dict) and data.keys().isdisjoint(('review_history', 'direct_review', 'read_failures')):
                data.update(review_history=[], direct_review=[], read_failures={})
            draft = reader.decode(_Draft, data)
            # Version 1 drafts may still contain the caller's untrimmed UUID.
            if (draft.serial_no, draft.session_uuid.strip()) != (session.serial_no, session.session_uuid):
                raise B3Error('SESSION_CONFLICT', '다른 검사 세션의 초안입니다.')
            if session.batch.screens and (session.batch.screens != draft.batch.screens
                                          or session.batch.sha256_by_name != draft.batch.sha256_by_name):
                raise B3Error('SESSION_CONFLICT', '작성 중 검사와 다른 사진 묶음입니다.')
            live_templates = session.templates
            state = _review_state(draft)
            state['_draft_media_cache'] = {id(data): (data, digest) for digest, data in reader.verified.items()}
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
            raise B3Error('INVALID_DRAFT', '저장된 검사 초안이나 사진 데이터를 읽을 수 없습니다.') from exc
        vars(session).update(state)
        session._replace_templates(live_templates)
