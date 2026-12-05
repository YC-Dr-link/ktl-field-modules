"""Four-band color diagnostics and lossless, slot-labelled review sheets."""

from collections.abc import Sequence
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .contracts import CropError, FieldChunk, TileSheetBundle
from .lcd_processor import MAX_CHUNK_WIDTH


def color_svd_diag_bgr(bgr: np.ndarray) -> np.ndarray:
    """Map distance from the dominant background along the first RGB component."""
    if not (isinstance(bgr, np.ndarray) and bgr.ndim == 3
            and bgr.shape[0] > 0 and bgr.shape[1] > 0 and bgr.shape[2] == 3):
        raise CropError("INVALID_IMAGE", "Expected non-empty HxWx3 RGB array")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w, _ = rgb.shape
    x_mat = rgb.reshape(-1, 3)
    xc = x_mat - x_mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    t = (xc @ vt[0]).reshape(h, w)
    q1, q99 = np.percentile(t, [1, 99])
    if q99 - q1 < 1e-6:
        a_map = np.zeros((h, w), dtype=np.float32)
    else:
        tc = np.clip(t, q1, q99)
        hist, edges = np.histogram(tc, bins=48)
        peak = int(np.argmax(hist))
        bg_mode = 0.5 * (edges[peak] + edges[peak + 1])
        sign = 1.0 if (q99 - bg_mode) >= (bg_mode - q1) else -1.0
        u = np.maximum(0.0, sign * (t - bg_mode))
        denom = max(float(np.percentile(u, 99)), 1e-6)
        a_map = np.clip(u / denom, 0.0, 1.0)

    diag = np.full(bgr.shape, 255, dtype=np.uint8)
    # OpenCV channel order for orange, violet, and dark navy.
    diag[a_map >= 0.18] = (20, 115, 255)
    diag[a_map >= 0.58] = (210, 35, 185)
    diag[a_map >= 0.78] = (65, 25, 15)
    return diag


def _decode_chunk(data: bytes, *, max_width: int | None = None) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            if max_width is not None and image.width > max_width:
                raise CropError("OVERSIZED_FIELD_CHUNK", f"Decoded field chunk is {image.width}px wide")
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (Image.DecompressionBombError, OSError, ValueError, TypeError) as exc:
        raise CropError("DECODE_FAILED", "Could not decode the field chunk.") from exc


def _png(bgr: np.ndarray) -> bytes:
    # A fresh RGB image has no palette, profile, text, DPI, or source metadata.
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def render_color_svd_diag_png(chunk_png_bytes: bytes) -> bytes:
    return _png(color_svd_diag_bgr(_decode_chunk(chunk_png_bytes)))


_PATCH_H = 88
_HEADER_H = 22
_GAP = 6
_WALL = 14
_CELL_SIDE_MARGIN = 10
_SLATE = (62, 54, 50)
_PAD = (247, 245, 244)
_CELL_H = 2 + _HEADER_H + _PATCH_H + _GAP + _PATCH_H + 2


def _patch(data):
    bgr = _decode_chunk(data, max_width=MAX_CHUNK_WIDTH)
    h, w = bgr.shape[:2]
    if h == _PATCH_H:
        return bgr
    target_w = max(2, round(w * (_PATCH_H / h)))
    if target_w > MAX_CHUNK_WIDTH:
        raise CropError("OVERSIZED_FIELD_CHUNK", f"Resized field chunk would be {target_w}px wide")
    interpolation = cv2.INTER_AREA if h > _PATCH_H else cv2.INTER_CUBIC
    return cv2.resize(bgr, (target_w, _PATCH_H), interpolation=interpolation)


def _draw_cell(cell, patch, label):
    cell[:] = 0
    cell[1:-1, 1:-1] = 255
    interior = cell[2:-2, 2:-2]
    interior[:] = _PAD
    header = interior[:_HEADER_H]
    header[:] = _SLATE
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(label, font, 1.0, 1)[0][0]
    scale = min(0.55, (header.shape[1] - 2) / width)
    (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
    origin = ((header.shape[1] - tw) // 2, (_HEADER_H + th) // 2)
    cv2.putText(header, label, origin, font, scale, (255, 255, 255), 1, cv2.LINE_8)

    # A full-width patch occupies even the side borders when the sheet budget is tight.
    x = (cell.shape[1] - patch.shape[1]) // 2
    strip = cell[2:-2, x:x + patch.shape[1]]
    strip[_HEADER_H:_HEADER_H + _PATCH_H] = patch
    strip[_HEADER_H + _PATCH_H + _GAP:] = color_svd_diag_bgr(patch)


def _sheet_batches(chunks, max_slots, cols):
    max_rows = (max_slots + cols - 1) // cols
    for start in range(0, len(chunks), max_slots):
        batch = [(chunk, _patch(chunk.chunk_png_bytes)) for chunk in chunks[start:start + max_slots]]
        widest = max(patch.shape[1] for _, patch in batch)
        column_width = widest + 2 * _CELL_SIDE_MARGIN + _WALL
        fitting_cols = max(1, (MAX_CHUNK_WIDTH - _WALL) // column_width)
        n_cols = min(cols, fitting_cols)
        capacity = max_rows * n_cols
        for offset in range(0, len(batch), capacity):
            group = batch[offset:offset + capacity]
            yield group, min(n_cols, len(group))


def compose_e1_tile_sheets(
    chunks: Sequence[FieldChunk], *, max_slots_per_sheet: int = 9, cols: int = 3,
) -> tuple[TileSheetBundle, ...]:
    if (type(max_slots_per_sheet) is not int or not 1 <= max_slots_per_sheet <= 18
            or type(cols) is not int or cols < 1):
        raise CropError("INVALID_TILE_CONFIG", "Expected 1 to 18 slots and at least one column.")
    sheets = []
    for batch, n_cols in _sheet_batches(chunks, max_slots_per_sheet, cols):
        widest = max(patch.shape[1] for _, patch in batch)
        cell_w = min(MAX_CHUNK_WIDTH, widest + 2 * _CELL_SIDE_MARGIN)
        wall_x = min(_WALL, (MAX_CHUNK_WIDTH - cell_w) // 2)
        n_rows = (len(batch) + n_cols - 1) // n_cols
        sheet_w = wall_x + n_cols * (cell_w + wall_x)
        sheet_h = _WALL + n_rows * (_CELL_H + _WALL)
        sheet = np.full((sheet_h, sheet_w, 3), _SLATE, dtype=np.uint8)
        pairs = []
        for i, (chunk, patch) in enumerate(batch):
            r, c = divmod(i, n_cols)
            label = f"R{r + 1}C{c + 1}"
            x = wall_x + c * (cell_w + wall_x)
            y = _WALL + r * (_CELL_H + _WALL)
            _draw_cell(sheet[y:y + _CELL_H, x:x + cell_w], patch, label)
            pairs.append((label, chunk.chunk_id))
        sheets.append(TileSheetBundle(f"e1_sheet_{len(sheets) + 1:02d}", _png(sheet), tuple(pairs)))
    return tuple(sheets)
