"""Rectify record tables and extract local or shareable crops, in page order."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal

import cv2
import numpy as np
import pypdfium2 as pdfium

from .contracts import (
    CropError, LocalCrop, PageCropBundle, PreAICheckResult, SafeImage, _read_preset, _relative_box,
)

_PDF_LOCK = Lock()  # PDFium cannot execute concurrently, even on different documents.


_BUILTIN_ID = "ktl_record_default"
_PROTECTED_IDS = {_BUILTIN_ID, "doc_ktl_record", "photo_mask"}
_ID_PATTERN = re.compile(r"[0-9A-Za-z가-힣_-]{1,64}")
_DEFAULT_BAR_RATIO = 0.55


def _file_path(value: str | Path) -> Path:
    path = Path(value)
    if "\x00" in str(path):
        raise CropError("INVALID_INPUT", "Invalid file path")
    return path


def _preset_id(value, *, editable=False) -> str:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise CropError("INVALID_PRESET", "Expected 1–64 characters from 0-9, A-Z, a-z, 가-힣, _ or -")
    # Windows resolves these filenames case-insensitively.
    if editable and value.lower() in _PROTECTED_IDS:
        raise CropError("PROTECTED_PRESET", f"Read-only preset: {value}")
    return value


def _bar_ratio(value, error_code="INVALID_BAR_RATIO") -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0.05 <= value <= 0.95:
        raise CropError(error_code, "A bar ratio must be a number from 0.05 through 0.95")
    return float(value)


def _valid_target_width(width) -> bool:
    return type(width) is int and 2 <= width <= 8192


def _validate_doc_preset(preset: dict) -> None:
    if "preset_id" in preset:
        _preset_id(preset["preset_id"])
    seen = set()
    key_field = None
    try:
        rule = preset["orientation_rule"]
        if not isinstance(rule, dict) or any(
            key in rule and not isinstance(rule[key], str) for key in ("aspect", "upside_down")
        ):
            raise ValueError("Invalid orientation rule")
        bars = preset.get("editor_bars", {})
        if not isinstance(bars, dict):
            raise ValueError("Expected an editor_bars object")
        for axis in ("h_bar_ratio", "v_bar_ratio"):
            if axis in bars:
                _bar_ratio(bars[axis], "INVALID_PRESET")
        for name in ("top", "bottom"):
            table = preset["tables"][name]
            width = table.get("target_width", 1400)
            if not _valid_target_width(width) or not isinstance(table["crops"], list):
                raise ValueError(f"Invalid {name} table")
            for crop in table["crops"]:
                key, route = crop["key"], crop["route"]
                if not isinstance(key, str) or not key or key in seen:
                    raise ValueError(f"Duplicate or invalid field key: {key}")
                if route not in ("local", "ai", "skip"):
                    raise ValueError(f"Invalid route for {key}")
                for option in ("strip_prefix", "strip_suffix"):
                    value = crop.get(option, "")
                    if not isinstance(value, str):
                        raise ValueError(f"{option} must be a string for {key}")
                    if value and route != "local":
                        raise ValueError(f"{option} requires the local route for {key}")
                is_key = crop.get("is_key", False)
                if type(is_key) is not bool:
                    raise ValueError(f"is_key must be boolean for {key}")
                if is_key:
                    if key_field is not None or route != "local":
                        raise ValueError("At most one local field can be the key")
                    key_field = key
                seen.add(key)
                _relative_box(crop["rel_box"])
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CropError("INVALID_PRESET", f"Invalid document preset: {exc}") from exc


def _doc_preset(path):
    preset = _read_preset("doc_ktl_record.json", None if path is None else _file_path(path))
    _validate_doc_preset(preset)
    return preset


def list_presets(user_dir: str | Path | None = None) -> list[str]:
    """Return the built-in ID first, followed by sorted, valid user preset IDs."""
    ids = set()
    if user_dir is not None:
        for path in _file_path(user_dir).glob("*.json"):
            if not path.is_file():
                continue
            try:
                preset = _doc_preset(path)
                ids.add(_preset_id(preset.get("preset_id"), editable=True))
            except CropError:
                continue
    return [_BUILTIN_ID, *sorted(ids)]


def save_preset(preset_data: dict, user_dir: str | Path) -> Path:
    """Validate, then atomically create or replace the UTF-8 JSON file."""
    if not isinstance(preset_data, dict):
        raise CropError("INVALID_PRESET", "Expected a preset object")
    preset_id = _preset_id(preset_data.get("preset_id"), editable=True)
    _validate_doc_preset(preset_data)
    try:
        text = json.dumps(preset_data, ensure_ascii=False, allow_nan=False, indent=2)
        payload = (text + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise CropError("INVALID_PRESET", "Preset is not valid UTF-8 JSON") from exc

    directory = _file_path(user_dir)
    target = directory / f"{preset_id}.json"
    temp_path = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(payload)
        temp_path.replace(target)
    except OSError as exc:
        raise CropError("PRESET_IO_ERROR", str(exc)) from exc
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
    return target


def delete_preset(preset_id: str, user_dir: str | Path) -> None:
    """Delete a user preset by ID."""
    preset_id = _preset_id(preset_id, editable=True)
    target = _file_path(user_dir) / f"{preset_id}.json"
    try:
        target.unlink()
    except FileNotFoundError as exc:
        raise CropError("PRESET_NOT_FOUND", f"No preset named {preset_id}") from exc
    except OSError as exc:
        raise CropError("PRESET_IO_ERROR", str(exc)) from exc


def _selected_pages(page_indices: Iterator[int] | None, count: int) -> Sequence[int]:
    if page_indices is None:
        return range(count)
    selected = {}
    for idx in page_indices:
        if type(idx) is not int or not 0 <= idx < count:
            raise CropError("PAGE_OUT_OF_RANGE", f"Page index out of range: {idx}")
        selected[idx] = None
    return tuple(selected)


def _read_pages(path: str | Path, page_indices: Iterable[int] | None = None) -> Iterator[tuple[int, np.ndarray, str]]:
    indices = None
    if page_indices is not None:
        message = "page_indices must be a sequence of integers"
        if isinstance(page_indices, (str, bytes)) or not isinstance(page_indices, Iterable):
            raise CropError("PAGE_OUT_OF_RANGE", message)
        try:
            indices = iter(page_indices)
        except TypeError as exc:
            raise CropError("PAGE_OUT_OF_RANGE", message) from exc

    path = _file_path(path)
    suffix = path.suffix.lower()
    if suffix not in (".pdf", ".png", ".jpg", ".jpeg"):
        raise CropError("UNSUPPORTED_FORMAT", f"Unsupported document extension {suffix}")
    try:
        if suffix != ".pdf":
            if not _selected_pages(indices, 1):
                return
            data = np.fromfile(path, dtype=np.uint8)
            flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            image = cv2.imdecode(data, flags) if data.size else None
            if image is None:
                raise CropError("INVALID_IMAGE", "Could not decode document image")
            yield 0, image, hashlib.sha256(data).hexdigest()
            return
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        with _PDF_LOCK:
            document = pdfium.PdfDocument(data)
        try:
            with _PDF_LOCK:
                count = len(document)
            for index in _selected_pages(indices, count):
                with _PDF_LOCK, closing(document[index]) as page:
                    with closing(page.render(scale=200 / 72, force_bitmap_format=pdfium.raw.FPDFBitmap_BGR)) as bitmap:
                        image = bitmap.to_numpy().copy()
                yield index, image, digest
        finally:
            with _PDF_LOCK:
                document.close()
    except OSError as exc:
        raise CropError("INPUT_READ_FAILED", f"Cannot read {path.name}") from exc
    except (pdfium.PdfiumError, cv2.error) as exc:
        raise CropError("DECODE_FAILED", f"Cannot decode {path.name}") from exc


def _line_masks(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = ink.shape
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1))
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 30)))
    return (cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal),
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, vertical))


def _find_tables(image):
    h, w = image.shape[:2]
    mask = cv2.bitwise_or(*_line_masks(image))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        _, y, cw, ch = cv2.boundingRect(contour)
        if cw > 0.55 * w and ch > 0.10 * h:
            candidates.append((y, contour))
    return [c for _, c in sorted(candidates, key=lambda pair: pair[0])]


def _validate_bgr(image: np.ndarray) -> None:
    if not (isinstance(image, np.ndarray) and image.ndim == 3
            and image.shape[0] > 0 and image.shape[1] > 0 and image.shape[2] == 3):
        raise CropError("INVALID_IMAGE", "Expected non-empty HxWx3 BGR array")


def fix_orientation(image: np.ndarray, rule: dict):
    """Return upright BGR pixels, ordered contours and an upright-to-input transform."""
    _validate_bgr(image)
    h, w = image.shape[:2]
    to_source = np.eye(3)
    if rule.get("aspect") == "portrait" and w > h:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        to_source = np.array([[0, 1, 0], [-1, 0, h - 1], [0, 0, 1]], dtype=float)
    tables = _find_tables(image)
    if (rule.get("upside_down") == "smaller_table_top" and len(tables) >= 2
            and cv2.boundingRect(tables[0])[3] > cv2.boundingRect(tables[-1])[3]):
        h, w = image.shape[:2]
        image = cv2.rotate(image, cv2.ROTATE_180)
        to_source = to_source @ np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]])
        tables = _find_tables(image)
    return image, tables, to_source


def warp_table(image: np.ndarray, contour: np.ndarray, target_width: int = 1400):
    """Return the rectified BGR table and its table-to-upright transform."""
    _validate_bgr(image)
    if not _valid_target_width(target_width):
        raise CropError("INVALID_PRESET", "Table target_width must be an integer in 2..8192")
    hull = cv2.convexHull(contour)
    corners = cv2.approxPolyDP(hull, 0.015 * cv2.arcLength(hull, True), True)
    if len(corners) != 4:
        corners = cv2.boxPoints(cv2.minAreaRect(hull))
    points = corners.reshape(-1, 2).astype(np.float32)
    left, right = np.split(points[np.argsort(points[:, 0])], 2)
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    target_height = max(2, round(float(height / width) * (target_width - 1)) + 1)
    src = np.float32([tl, tr, br, bl])
    x, y = target_width - 1, target_height - 1
    dst = np.float32([[0, 0], [x, 0], [x, y], [0, y]])
    transform = cv2.getPerspectiveTransform(src, dst)
    pixels = cv2.warpPerspective(image, transform, (target_width, target_height),
                                 borderMode=cv2.BORDER_REPLICATE)
    return pixels, cv2.getPerspectiveTransform(dst, src)


@dataclass
class _Table:
    pixels: np.ndarray
    to_source: np.ndarray
    xs: list[float]
    ys: list[float]


def _warp_tables(upright, contours, to_source, preset):
    if len(contours) < 2:
        return {}
    bars = preset.get("editor_bars", {})
    h_ratio = bars.get("h_bar_ratio", _DEFAULT_BAR_RATIO)
    v_ratio = bars.get("v_bar_ratio", 0.25)
    result = {}
    for name, contour in (("top", contours[0]), ("bottom", contours[-1])):
        width = preset["tables"][name].get("target_width", 1400)
        pixels, to_upright = warp_table(upright, contour, width)
        # Use the lightest channel so colored field ink does not look like dark grid rules.
        b, g, r = cv2.split(pixels)
        xs, ys = _table_grid(cv2.max(cv2.max(b, g), r), h_ratio, v_ratio)
        result[name] = _Table(pixels, to_source @ to_upright, xs, ys)
    return result


def _aligned_tables(source, preset):
    rule = preset["orientation_rule"]
    upright, contours, to_source = fix_orientation(source, rule)
    tables = _warp_tables(upright, contours, to_source, preset)
    if tables and rule.get("upside_down") == "smaller_table_top":
        top_cols = len(tables["top"].xs) - 1
        bottom_cols = len(tables["bottom"].xs) - 1
        if top_cols >= 4 and bottom_cols == 2:
            h, w = upright.shape[:2]
            rot180 = np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]])
            upright = cv2.rotate(upright, cv2.ROTATE_180)
            tables = _warp_tables(upright, _find_tables(upright), to_source @ rot180, preset)
    return tables


def _png(pixels):
    ok, buf = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise CropError("ENCODE_FAILED", "PNG encoding failed")
    return buf.tobytes()


def inspect_crop_before_ai(
    png_bytes: bytes,
    *,
    kind: Literal["date_column", "field"] = "field",
) -> PreAICheckResult:
    """Inspect decoded crop pixels before submitting them for recognition."""
    if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
        return PreAICheckResult("blocked", "INVALID_CROP_IMAGE")
    try:
        image = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None or min(image.shape[:2]) < 4:
        return PreAICheckResult("blocked", "INVALID_CROP_IMAGE")

    h, w = image.shape[:2]
    # Only candidate seal pixels need signed channel differences.
    candidates = cv2.inRange(image, (0, 0, 150), (200, 95, 255))
    if cv2.countNonZero(candidates) >= 60:
        b, g, r = image[candidates != 0].astype(np.int16).T
        count = np.count_nonzero(((r - g) >= 75) & ((r - b) >= 55))
        if count >= 60 and count / (h * w) >= 0.012:
            return PreAICheckResult("blocked", "RED_STAMP_DETECTED")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x0, x1 = max(1, round(0.12 * w)), min(w - 1, round(0.88 * w))
    if x1 > x0:
        coverage = 0.55 if kind == "date_column" else 0.88
        span_h = max(12, math.ceil(coverage * h))
        dark = cv2.inRange(gray[:, x0:x1], 0, 199)
        # A vertical opening acts on independent columns. Skip those with too little ink.
        totals = cv2.reduce(dark, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)[0]
        eligible = totals >= 255 * span_h
        if np.any(eligible):
            # An even-height kernel shifts the opened line down one pixel.
            columns = cv2.copyMakeBorder(dark[:, eligible], 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=0)
            vertical = cv2.morphologyEx(columns, cv2.MORPH_OPEN, np.ones((span_h, 1), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if np.any(np.count_nonzero(vertical, axis=0) >= coverage * h):
                return PreAICheckResult("blocked", "INTERIOR_COLUMN_LINE")

    px = max(1, min(w // 4, round(0.06 * w)))
    py = max(1, min(h // 4, round(0.06 * h)))
    inner = gray[py:-py, px:-px]
    ink = cv2.inRange(inner, 0, 229)
    # Keep bright colored content such as orange date marks out of the table-rule mask.
    rule_ink = cv2.inRange(image[py:-py, px:-px], (0, 0, 0), (229, 229, 229))
    horizontal = np.ones((1, max(16, inner.shape[1] // 3)), np.uint8)
    rules = cv2.morphologyEx(rule_ink, cv2.MORPH_OPEN, horizontal)
    ink = cv2.subtract(ink, cv2.dilate(rules, np.ones((3, 3), np.uint8)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if cv2.countNonZero(ink) < 20:
        return PreAICheckResult("blank", "EMPTY_CROP_CONTENT")
    return PreAICheckResult("pass", "")


def _crop_page(source, index, digest, preset, outlines=None):
    tables = _aligned_tables(source, preset)
    if not tables:
        return PageCropBundle(index, None, (), (), ("TABLE_NOT_FOUND",))
    top, bottom = tables["top"], tables["bottom"]
    top_cols, top_rows = len(top.xs) - 1, len(top.ys) - 1
    bot_cols, bot_rows = len(bottom.xs) - 1, len(bottom.ys) - 1
    if preset.get("skip_layout_check") is not True and not (
        2 <= top_cols <= 3 and top_rows >= 5 and bot_cols >= 4 and bot_rows >= 5
    ):
        return PageCropBundle(index, None, (), (), ("TABLE_LAYOUT_MISMATCH",))
    local, shareable = [], []
    serial = None
    for name, table in tables.items():
        h, w = table.pixels.shape[:2]
        for crop in preset["tables"][name]["crops"]:
            if crop["route"] == "skip":
                continue
            key, box = crop["key"], _relative_box(crop["rel_box"])
            if (name == "bottom" and box[0] < 0.05 and box[2] <= 0.25
                    and len(bottom.xs) > 2 and 0.08 <= bottom.xs[1] <= 0.25):
                snapped_right = min(box[2], bottom.xs[1] - 0.005)
                if snapped_right > box[0] + 0.03:
                    box = (box[0], box[1], snapped_right, box[3])
            # Round inward so a fractional boundary cannot include the adjoining column.
            x0, y0 = math.ceil(box[0] * w), math.ceil(box[1] * h)
            x1, y1 = math.floor(box[2] * w), math.floor(box[3] * h)
            if x0 >= x1 or y0 >= y1:
                raise CropError("EMPTY_CROP", f"No whole pixels in {key}")
            data = _png(table.pixels[y0:y1, x0:x1])
            if crop["route"] == "local":
                item = LocalCrop(key, data, box,
                                 strip_prefix=crop.get("strip_prefix", ""),
                                 strip_suffix=crop.get("strip_suffix", ""))
                local.append(item)
                if crop.get("is_key") or (key == "serial_no" and serial is None):
                    serial = item
            else:
                shareable.append(SafeImage(f"{key}_p{index}", data, digest))
            if outlines is not None:
                corners = np.float32([[[x0, y0], [x1-1, y0], [x1-1, y1-1], [x0, y1-1]]])
                quad = cv2.perspectiveTransform(corners, table.to_source)[0]
                outlines.append((key, crop["route"], np.rint(quad).astype(np.int32)))
    return PageCropBundle(index, serial, tuple(local), tuple(shareable))


def record_page_count(source: str | Path) -> int:
    """Count pages without rendering any of them. Raster inputs have one page."""
    path = Path(source)
    if path.suffix.lower() != ".pdf":
        return 1
    with _PDF_LOCK, closing(pdfium.PdfDocument(str(path))) as document:
        return len(document)


def crop_document(
    pdf_path: str | Path | None = None, preset: str | Path | None = None, *,
    user_dir: str | Path | None = None, page_indices: Iterable[int] | None = None,
    input_path: str | Path | None = None, preset_path: str | Path | None = None,
) -> list[PageCropBundle]:
    """Crop selected pages once in request order, or all pages in document order."""
    # Retain the original keyword names for callers using image paths or preset files.
    if input_path is not None:
        if pdf_path is not None:
            raise TypeError("Specify only one of pdf_path and input_path")
        pdf_path = input_path
    if pdf_path is None:
        raise TypeError("A document path is required")
    if preset_path is not None:
        if preset is not None:
            raise TypeError("Specify only one of preset and preset_path")
        preset = preset_path
    if preset == _BUILTIN_ID:
        preset = None
    elif user_dir is not None and isinstance(preset, str) and not _file_path(preset).suffix:
        preset = _file_path(user_dir) / f"{_preset_id(preset)}.json"
    config = _doc_preset(preset)
    with closing(_read_pages(pdf_path, page_indices)) as pages:
        return [_crop_page(image, index, digest, config) for index, image, digest in pages]


def _grid_edges(mask, axis, ratio):
    # Collapse thick lines to their center. Warped outer borders correspond to 0 and 1.
    # Repeated strokes can cover most of an axis in total while lying in separate cells.
    # Require a continuous rule before projecting it onto the perpendicular axis.
    span = max(1, math.ceil(mask.shape[axis] * ratio))
    size = (1, span) if axis == 0 else (span, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
    continuous = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    profile = continuous.mean(axis=axis) / 255
    indices = np.flatnonzero(profile >= ratio)
    interior = []
    if indices.size:
        for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            # A thick outer rule may have its center inside the table after rectification.
            # Its edge still meets the existing border margin.
            last = max(len(profile) - 1, 1)
            if group[0] > 0.006 * last and group[-1] < 0.994 * last:
                interior.append(float((group[0] + group[-1]) / (2 * last)))
    return [0.0, *interior, 1.0]


def _table_grid(table, h_bar_ratio, v_bar_ratio):
    h_lines, v_lines = _line_masks(table)
    xs = _grid_edges(v_lines, axis=0, ratio=v_bar_ratio)
    ys = _grid_edges(h_lines, axis=1, ratio=h_bar_ratio)
    return xs, ys


def _cells(table, h_bar_ratio, v_bar_ratio):
    xs, ys = _table_grid(table, h_bar_ratio, v_bar_ratio)
    return [(x0, y0, x1, y1) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])]


def detect_cells_for_editor(
    source: str | Path | np.ndarray,
    bottom_table: np.ndarray | None = None,
    *,
    page_index: int = 0,
    preset_path: str | Path | None = None,
    h_bar_ratio: float | None = None,
    v_bar_ratio: float | None = None,
) -> dict[str, list[tuple[float, float, float, float]]]:
    """Find normalized cells; explicit axis ratios take priority over document settings."""
    if type(page_index) is not int or page_index < 0:
        raise CropError("PAGE_OUT_OF_RANGE", f"Page index out of range: {page_index}")
    if h_bar_ratio is not None:
        h_bar_ratio = _bar_ratio(h_bar_ratio)
    if v_bar_ratio is not None:
        v_bar_ratio = _bar_ratio(v_bar_ratio)
    if isinstance(source, np.ndarray):
        _validate_bgr(source)
        if bottom_table is None:
            raise ValueError("Pass both rectified BGR tables")
        _validate_bgr(bottom_table)
        h = _DEFAULT_BAR_RATIO if h_bar_ratio is None else h_bar_ratio
        v = _DEFAULT_BAR_RATIO if v_bar_ratio is None else v_bar_ratio
        return {"top": _cells(source, h, v), "bottom": _cells(bottom_table, h, v)}
    if bottom_table is not None:
        raise ValueError("A document path takes no second table")
    preset = _doc_preset(preset_path)
    bars = preset.get("editor_bars", {})
    h = bars.get("h_bar_ratio", _DEFAULT_BAR_RATIO) if h_bar_ratio is None else h_bar_ratio
    v = bars.get("v_bar_ratio", _DEFAULT_BAR_RATIO) if v_bar_ratio is None else v_bar_ratio
    with closing(_read_pages(source)) as pages:
        for index, image, _ in pages:
            if index == page_index:
                tables = _aligned_tables(image, preset)
                return {name: _cells(tables[name].pixels, h, v) if tables else [] for name in ("top", "bottom")}
    raise CropError("PAGE_OUT_OF_RANGE", f"Page {page_index} does not exist")
