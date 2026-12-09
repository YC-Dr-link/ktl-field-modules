"""Four-band color diagnostics and lossless, slot-labelled review sheets."""

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .contracts import MAX_CHUNK_WIDTH, CropError, FieldChunk, TileSheetBundle


def png_size(data: bytes) -> tuple[int, int]:
    """Verify the PNG container and decode its pixels before accepting evidence."""
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError("Supply lossless PNG crops")
        image.verify()
    with Image.open(BytesIO(data)) as image:
        image.load()
        return image.size


def verify_panel_field(panel_png: bytes, field_box, field_png: bytes) -> None:
    """Require the generic reader's full-resolution field pixels to belong to this panel rectangle."""
    with Image.open(BytesIO(panel_png)) as panel, Image.open(BytesIO(field_png)) as field:
        expected = panel.crop(tuple(field_box)).convert("RGBA")
        actual = field.convert("RGBA")
        if expected.size != actual.size or expected.tobytes() != actual.tobytes():
            raise ValueError("Field pixels do not match the panel rectangle")


def capture_source_rectangles(photo, source_bytes, screen, field, panel_box, field_box):
    """For a reader-owned photo ID and boxes, derive both crops from the one supplied source raster."""
    import hashlib
    def crop(image, box):
        if (len(box) != 4 or not all(type(v) is int for v in box)
                or not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height)):
            raise ValueError("Capture rectangle outside reader source")
        return image.crop(tuple(box))
    def png(image):
        out = BytesIO()
        image.save(out, "PNG")
        return out.getvalue()
    with Image.open(BytesIO(source_bytes)) as im:
        panel = crop(im, panel_box)
        return dict(photo=photo, source_sha256=hashlib.sha256(source_bytes).hexdigest(), screen=screen,
                    field=field, source_size=im.size, panel_box=panel_box, field_box=field_box,
                    panel_png=png(panel), field_png=png(crop(panel,field_box)))


# Index by ink strength; numeric maxima must be taken before palette lookup.
INK_PALETTE_BGR = np.array([(255, 255, 255), (20, 115, 255), (210, 35, 185), (65, 25, 15)], dtype=np.uint8)
# The diameter of a +/-1 LSB RGB noise cube bounds its projection onto any unit PC.
_NOISE_SPAN = 2 * np.sqrt(3) / 255 + 1e-6


def color_svd_diag_bgr(bgr: np.ndarray) -> np.ndarray:
    """Map distance from the dominant background along the first RGB component."""
    if not (isinstance(bgr, np.ndarray) and bgr.ndim == 3
            and bgr.shape[0] > 0 and bgr.shape[1] > 0 and bgr.shape[2] == 3):
        raise CropError("INVALID_IMAGE", "Expected non-empty HxWx3 RGB array")
    return _patch_projection(bgr).colors()


@dataclass(frozen=True)
class InkProjection:
    # Nonnegative distance along PC1. NaN denotes an unobservable sample.
    u: np.ndarray
    p99: float

    def normalized(self):
        return np.clip(self.u / self.p99, 0.0, 1.0)

    def grades(self):
        a = self.normalized()
        grades = np.zeros(a.shape, dtype=np.uint8)
        for level, threshold in enumerate((0.18, 0.58, 0.78), start=1):
            grades[a >= threshold] = level
        return grades

    def colors(self):
        colors = INK_PALETTE_BGR[self.grades()]
        y, x = np.nonzero(np.isnan(self.u))
        colors[y, x] = 0
        yellow = (x + y) % 6 < 3
        colors[y[yellow], x[yellow]] = (0, 215, 255)
        return colors


def _glare_mask(pixels_bgr):
    saturated = np.min(pixels_bgr, axis=1) >= 245
    if saturated.any():
        b, g, r = (pixels_bgr.astype(np.int32) >> 3).T
        bins = (r << 10) | (g << 5) | b
        counts = np.bincount(bins)
        mode = counts.argmax()
        if 2 * np.count_nonzero(saturated & (bins == mode)) >= counts[mode]:
            saturated.fill(False)
    return saturated


def _ink_projection(pixels_bgr, keep_sparse):
    glare = _glare_mask(pixels_bgr)
    visible = pixels_bgr[~glare] if glare.any() else pixels_bgr
    x_mat = visible[:, ::-1].astype(np.float32) / 255.0
    xc = x_mat - x_mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    t = xc @ vt[0]
    q1, q99 = np.percentile(t, [1, 99])
    if q99 - q1 <= _NOISE_SPAN:
        u = np.zeros(len(t), dtype=np.float32)
        denom = 1.0
        if keep_sparse:
            # The percentiles describe only the background. Use the farther
            # tail for polarity and scale, and suppress its background noise.
            delta = t - np.median(t)
            extreme = delta[np.argmax(np.abs(delta))]
            if abs(extreme) > _NOISE_SPAN:
                ink = delta * np.sign(extreme)
                u = np.where(ink > _NOISE_SPAN, ink, 0.0)
                denom = float(abs(extreme))
    else:
        tc = np.clip(t, q1, q99)
        hist, edges = np.histogram(tc, bins=48)
        peak = int(np.argmax(hist))
        bg_mode = 0.5 * (edges[peak] + edges[peak + 1])
        sign = 1.0 if (q99 - bg_mode) >= (bg_mode - q1) else -1.0
        u = np.maximum(0.0, sign * (t - bg_mode))
        denom = max(float(np.percentile(u, 99)), 1e-6)
    if glare.any():
        full = np.full(len(glare), np.nan, dtype=u.dtype)
        full[~glare] = u
        u = full
    return InkProjection(u, denom)


def ink_grades(pixels_bgr: np.ndarray, *, keep_sparse: bool, continuous: bool = False):
    """Return four bands, or retain the underlying projection for geometric alignment."""
    projection = _ink_projection(pixels_bgr, keep_sparse)
    return projection if continuous else projection.grades()


def _patch_projection(patch):
    projection = _ink_projection(patch.reshape(-1, 3), keep_sparse=False)
    return InkProjection(projection.u.reshape(patch.shape[:2]), projection.p99)


def _edge_widths(lines, blocked):
    """Measure each monotone transition once, at its strongest gradient."""
    if min(lines.shape) < 2:
        return
    slopes = np.diff(lines, axis=1)
    ink_edge = np.maximum(lines[:, :-1], lines[:, 1:]) >= 0.18
    adjacent = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1]], np.uint8)
    for polarity in (1, -1):
        directed = slopes * polarity
        # Quantization and nearest-neighbor alignment can repeat samples
        # inside an edge. Only the flat tails outside the transition are trimmed.
        ends = np.diff((directed >= 0).astype(np.int8), prepend=np.int8(0), append=np.int8(0), axis=1)
        rows, starts = np.nonzero(ends == 1)
        _, stops = np.nonzero(ends == -1)
        peaks = np.zeros(slopes.shape, np.uint8)
        eligible = np.where(ink_edge, directed, 0)
        candidates = []
        for row, start, stop in zip(rows, starts, stops):
            changes = np.flatnonzero(directed[row, start:stop] > 0)
            if not changes.size:
                continue
            stop = start + changes[-1] + 1
            start += changes[0]
            if blocked[row, start:stop + 1].any():
                continue
            peak = start + eligible[row, start:stop].argmax()
            if ink_edge[row, peak]:
                peaks[row, peak] = 1
                candidates.append((row, peak, start, stop))
        supported = cv2.dilate(peaks, adjacent, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        for row, peak, start, stop in candidates:
            if not supported[row, peak]:
                continue
            if stop - start == 1:
                yield 0.0, 0.8
                continue
            # The normalized line-spread function gives the spatial variance.
            # Interpolate 10% and 90% on the monotone edge-spread function.
            mass = slopes[row, start:stop].astype(np.float64) * polarity
            mass /= mass.sum()
            positions = np.arange(len(mass))
            centroid = mass @ positions
            variance = mass @ (positions - centroid) ** 2
            cumulative = np.r_[0.0, np.cumsum(mass)]
            lo, hi = np.interp((0.1, 0.9), cumulative, np.arange(len(cumulative)))
            yield np.sqrt(variance), hi - lo


def blur_veto(u):
    h, w = u.shape
    center = np.s_[h // 4:(3 * h) // 4, w // 4:(3 * w) // 4]
    blocked = cv2.dilate(np.isnan(u).astype(np.uint8), np.ones((3, 3), np.uint8))[center]
    core = u[center]
    widths = list(_edge_widths(core, blocked))
    widths.extend(_edge_widths(core.T, blocked.T))
    if len(widths) < 12:
        return False
    sigma, width = np.median(widths, axis=0)
    return bool(sigma >= 1.65 or width >= 4.2)


def midtone_anomaly_score(projection):
    # The central numeric row spans the field width. Omit top/bottom labels.
    h = projection.u.shape[0]
    row = projection.normalized()[h // 4:(3 * h) // 4]
    spreads = []
    for count in (4, 5, 6):
        fractions = []
        for segment in np.array_split(row, count, axis=1):
            observed = np.count_nonzero(np.isfinite(segment))
            if observed:
                midtones = np.count_nonzero((0.20 <= segment) & (segment <= 0.70))
                fractions.append(midtones / observed)
        spreads.append(max(fractions) - np.median(fractions) if fractions else 0.0)
    return float(np.median(spreads))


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
    """Legacy chunk renderer, using the sheet's 88px display grid."""
    return _png(color_svd_diag_bgr(_patch(chunk_png_bytes)))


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


def _sheet_diagnostic(chunk, patch):
    if chunk.diag_png_bytes is None:
        projection = _patch_projection(patch)
        return projection.colors(), chunk.blur_veto or blur_veto(projection.u)
    data = chunk.diag_png_bytes
    try:
        if not isinstance(data, bytes) or not data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82"):
            raise ValueError("Incomplete diagnostic PNG")
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != patch.shape[1::-1]:
                raise ValueError("Expected an RGB diagnostic PNG matching the display crop")
            image.verify()
        return _decode_chunk(data, max_width=MAX_CHUNK_WIDTH), chunk.blur_veto
    except (CropError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise CropError("INVALID_DIAGNOSTIC", "Invalid or mismatched field diagnostic PNG.") from exc


def _draw_cell(cell, patch, diagnostic, label):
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
    strip[_HEADER_H + _PATCH_H + _GAP:] = diagnostic


def _sheet_batches(chunks, max_slots, cols):
    max_rows = (max_slots + cols - 1) // cols
    for start in range(0, len(chunks), max_slots):
        batch = []
        for chunk in chunks[start:start + max_slots]:
            if chunk.diag_png_bytes is None:
                patch = _patch(chunk.chunk_png_bytes)
            else:
                patch = _decode_chunk(chunk.chunk_png_bytes, max_width=MAX_CHUNK_WIDTH)
                if patch.shape[0] != _PATCH_H:
                    raise CropError("INVALID_DIAGNOSTIC", "A prepared diagnostic requires an 88px color crop.")
            batch.append((chunk, patch))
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
        veto_slots = []
        for i, (chunk, patch) in enumerate(batch):
            r, c = divmod(i, n_cols)
            label = f"R{r + 1}C{c + 1}"
            x = wall_x + c * (cell_w + wall_x)
            y = _WALL + r * (_CELL_H + _WALL)
            diagnostic, veto = _sheet_diagnostic(chunk, patch)
            _draw_cell(sheet[y:y + _CELL_H, x:x + cell_w], patch, diagnostic, label)
            if veto:
                veto_slots.append(label)
            pairs.append((label, chunk.chunk_id))
        sheets.append(TileSheetBundle(f"e1_sheet_{len(sheets) + 1:02d}", _png(sheet), tuple(pairs),
                                      blur_veto_slots=tuple(veto_slots)))
    return tuple(sheets)
