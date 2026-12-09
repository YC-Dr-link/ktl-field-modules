"""Stage 2 panel geometry and full-color field extraction."""

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from numbers import Real

import cv2
import numpy as np
from PIL import Image

from .contracts import MAX_CHUNK_WIDTH, CropError, FieldChunk, PanelMode, SafeImage, Stage1Result, TemplateSpec, TileSheetBundle
from .svd_tile import InkProjection, blur_veto, ink_grades, midtone_anomaly_score


def _clean_png(bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise CropError("ENCODE_FAILED", "Could not encode the panel or field.")
    data = memoryview(encoded)
    clean = bytearray(data[:8])
    offset = 8
    while offset < len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + length
        if kind in (b"IHDR", b"IDAT", b"IEND"):
            clean.extend(data[offset:end])
        offset = end
    return bytes(clean)


def _decode(data: bytes) -> np.ndarray:
    if data:
        try:
            # Read the image header to apply Pillow's pixel limit before OpenCV decodes it.
            with BytesIO(data) as stream, Image.open(stream):
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except (Image.DecompressionBombError, OSError, cv2.error, TypeError, ValueError) as exc:
            raise CropError("DECODE_FAILED", "Could not decode the image.") from exc
        if image is not None:
            return image
    raise CropError("DECODE_FAILED", "Could not decode the image.")


def _valid_box(box) -> bool:
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return False
    if not all(isinstance(v, Real) and not isinstance(v, bool) for v in box):
        return False
    left, top, right, bottom = box
    return 0 <= left < right <= 1 and 0 <= top < bottom <= 1


def _roi_bounds(image, box, padding=0.0):
    h, w = image.shape[:2]
    left, top, right, bottom = box
    dx, dy = padding * (right - left), padding * (bottom - top)
    x0 = min(w - 1, max(0, math.floor((left - dx) * w)))
    y0 = min(h - 1, max(0, math.floor((top - dy) * h)))
    x1 = max(x0 + 1, min(w, math.ceil((right + dx) * w)))
    y1 = max(y0 + 1, min(h, math.ceil((bottom + dy) * h)))
    return x0, y0, x1, y1


def _roi(image, box, padding=0.0):
    x0, y0, x1, y1 = _roi_bounds(image, box, padding)
    return image[y0:y1, x0:x1]


def _otsu(channel):
    return cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def _panel_masks(bgr, panel_mode):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = _otsu(cv2.GaussianBlur(gray, (5, 5), 0))
    saturation = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    if panel_mode == "tft_inner_white":
        yield "inner_white", cv2.bitwise_and(bright, cv2.inRange(saturation, 0, 45))
    else:
        yield "otsu", bright
        yield "sat", _otsu(saturation)
        yield "lab_b", _otsu(255 - cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 2])


def _inner_quad(mask):
    h, w = mask.shape
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if not 0.35 <= area / (h * w) <= 0.94 or area == (w - 1) * (h - 1):
        return None
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(contour)
    if area / max(1.0, rw * rh) < 0.80 or math.hypot(cx / w - 0.5, cy / h - 0.5) > 0.16:
        return None
    approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    points = approx.reshape(4, 2).astype(np.float32)
    delta = points - points.mean(axis=0)
    clockwise = points[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    return np.roll(clockwise, -np.argmin(clockwise.sum(axis=1)), axis=0)


@dataclass
class _Panel:
    display: np.ndarray
    source: str
    native: np.ndarray  # Rotated by quarter turns only; no interpolated RGB.
    native_to_display: np.ndarray


def _rectify_panel(
    photo: SafeImage, stage1: Stage1Result, panel_mode: PanelMode, canon_wh: tuple[int, int] | None,
) -> _Panel:
    """Warp a detected quad, or return the rotated tight ROI at native resolution."""
    box = stage1.lcd_box_ltrb
    if not _valid_box(box) or stage1.rot_cw not in (0, 90, 180, 270):
        raise CropError("INVALID_STAGE1_GEOMETRY", "Expected a normalized LCD box and quarter turn.")
    if panel_mode not in ("mono_lcd", "tft_inner_white"):
        raise CropError("INVALID_PANEL_MODE", "Unknown LCD panel mode.")
    if canon_wh is not None and not (
        isinstance(canon_wh, tuple) and len(canon_wh) == 2
        and all(type(n) is int and 2 <= n <= 4096 for n in canon_wh)
    ):
        raise CropError("INVALID_CANON_SIZE", "canon_wh must be integers in 2..4096")

    image = _decode(photo.clean_png_bytes)
    tight, padded = _roi(image, box), _roi(image, box, 0.08)
    if stage1.rot_cw:
        rotation = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE}[stage1.rot_cw]
        tight, padded = cv2.rotate(tight, rotation), cv2.rotate(padded, rotation)

    target_wh = tight.shape[1::-1] if canon_wh is None else (canon_wh[0] * 2, canon_wh[1] * 2)
    if min(padded.shape[:2]) >= 20 and min(target_wh) >= 2:
        for name, mask in _panel_masks(padded, panel_mode):
            corners = _inner_quad(mask)
            if corners is not None:
                x, y = target_wh[0] - 1, target_wh[1] - 1
                dst = np.float32([(0, 0), (x, 0), (x, y), (0, y)])
                transform = cv2.getPerspectiveTransform(corners, dst)
                flat = cv2.warpPerspective(padded, transform, target_wh, flags=cv2.INTER_CUBIC)
                return _Panel(flat, f"quad_{name}", padded, transform)
    return _Panel(tight, "fallback_vlm_rect", tight, np.eye(3))


def extract_lcd_panel(
    photo: SafeImage, stage1: Stage1Result, *, panel_mode: PanelMode = "mono_lcd",
    canon_wh: tuple[int, int] | None = None,
) -> tuple[bytes, str]:
    """Flatten a clear inner quad, falling back to the rotated tight Stage 1 box."""
    panel = _rectify_panel(photo, stage1, panel_mode, canon_wh)
    display = panel.display
    if canon_wh is not None and panel.source.startswith("fallback_"):
        display = cv2.resize(display, (canon_wh[0] * 2, canon_wh[1] * 2), interpolation=cv2.INTER_CUBIC)
    return _clean_png(display), panel.source


def _field_diagnostic(panel: _Panel, bounds, output_wh):
    """Analyze unresampled pixel centers inside the inverse-projected half-open field."""
    left, top, right, bottom = bounds
    width, height = output_wh
    sx, sy = width / (right - left), height / (bottom - top)
    # OpenCV resize maps centers by x' = (x - left + 0.5) * sx - 0.5.
    field_transform = np.array([[sx, 0, (0.5-left)*sx-0.5],
                                [0, sy, (0.5-top)*sy-0.5], [0, 0, 1]]) @ panel.native_to_display
    edges = np.float64([[[-0.5, -0.5], [width-0.5, -0.5],
                         [width-0.5, height-0.5], [-0.5, height-0.5]]])
    quad = cv2.perspectiveTransform(edges, np.linalg.inv(field_transform))[0]
    native_h, native_w = panel.native.shape[:2]
    x0, y0 = np.clip(np.floor(quad.min(axis=0)), (0, 0), (native_w, native_h)).astype(int)
    x1, y1 = np.clip(np.ceil(quad.max(axis=0)) + 1, (0, 0), (native_w, native_h)).astype(int)
    if x0 >= x1 or y0 >= y1:
        return InkProjection(np.zeros((height, width), np.float32), 1.0)

    # Map native centers to half-open display cells. A rectangular bounding crop
    # alone would include bezel pixels outside a slanted field in its SVD.
    y, x = np.ogrid[y0:y1, x0:x1]
    hx, hy, hw = field_transform
    divisor = hw[0]*x + hw[1]*y + hw[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (hx[0]*x + hx[1]*y + hx[2]) / divisor + 0.5
        v = (hy[0]*x + hy[1]*y + hy[2]) / divisor + 0.5
    inside = (0 <= u) & (u < width) & (0 <= v) & (v < height)
    if not inside.any():
        return InkProjection(np.zeros((height, width), np.float32), 1.0)
    source = ink_grades(panel.native[y0:y1, x0:x1][inside], keep_sparse=True, continuous=True)
    native_strength = np.zeros(inside.shape, dtype=source.u.dtype)
    native_strength[inside] = source.u

    local_transform = field_transform @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
    aligned = cv2.warpPerspective(native_strength, local_transform, output_wh, flags=cv2.INTER_NEAREST)
    # A perspective field can be compressed at one edge and enlarged at the
    # other. Pool all contributing centers; only empty cells use nearest.
    native_height = max(np.linalg.norm(quad[3]-quad[0]), np.linalg.norm(quad[2]-quad[1]))
    native_width = max(np.linalg.norm(quad[1]-quad[0]), np.linalg.norm(quad[2]-quad[3]))
    if native_height > height + 1e-8 or native_width > width + 1e-8:
        bins = v[inside].astype(np.intp) * width + u[inside].astype(np.intp)
        aligned.flat[bins] = 0
        # NaN intentionally wins if any contributing center was saturated.
        with np.errstate(invalid="ignore"):
            np.maximum.at(aligned.reshape(-1), bins, source.u)
    return InkProjection(aligned, source.p99)


def slice_template_chunks(
    photo: SafeImage, stage1: Stage1Result, template: TemplateSpec,
) -> tuple[FieldChunk, ...]:
    panel = _field_panel(photo, stage1, template)
    return _slice_panel_chunks(photo, stage1, template, panel)


def _field_panel(photo, stage1, template):
    panel = _rectify_panel(
        photo, stage1, template.panel_mode, (template.canon_w, template.canon_h),
    )
    if panel.source.startswith("fallback_") and min(panel.display.shape[:2]) < 88:
        panel.display = cv2.resize(panel.display, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        panel.native_to_display = np.float64([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])
    return panel


def _slice_panel_chunks(photo, stage1, template, panel):
    chunks = []
    for field in template.fields:
        if not _valid_box(field.rel_box):
            raise CropError("INVALID_FIELD_BOX", f"Invalid normalized box for {field.field_key}.")
        bounds = _roi_bounds(panel.display, field.rel_box)
        x0, y0, x1, y1 = bounds
        crop = panel.display[y0:y1, x0:x1]
        h, w = crop.shape[:2]
        target_w = max(2, round(w * (88.0 / h)))
        if target_w > MAX_CHUNK_WIDTH:
            raise CropError("OVERSIZED_FIELD_CHUNK",
                            f"Field {field.field_key} aspect ratio produces excessive width {target_w}px")
        if (w, h) != (target_w, 88):
            interpolation = cv2.INTER_AREA if h > 88 else cv2.INTER_CUBIC
            crop = cv2.resize(crop, (target_w, 88), interpolation=interpolation)
        diagnostic = _field_diagnostic(panel, bounds, (target_w, 88))
        chunks.append(FieldChunk(
            chunk_id=f"p{stage1.photo_index:03d}_r{template.revision}_{field.field_key}",
            photo_index=stage1.photo_index, template_key=template.template_key,
            template_revision=template.revision, field_key=field.field_key,
            chunk_png_bytes=_clean_png(crop), source_sha256=photo.source_sha256,
            lcd_box_ltrb=stage1.lcd_box_ltrb, rot_cw=stage1.rot_cw, flat_source=panel.source,
            diag_png_bytes=_clean_png(diagnostic.colors()),
            blur_veto=blur_veto(diagnostic.u),
            midtone_anomaly_score=midtone_anomaly_score(diagnostic),
        ))
    return tuple(chunks)


def capture_review_pixels(photo: SafeImage, stage1: Stage1Result, template: TemplateSpec, field: str) -> dict:
    """Derive the panel AND field from the same masked source and exact review transform."""
    panel = _field_panel(photo, stage1, template)
    spec = next(f for f in template.fields if f.field_key == field)
    chunk = next(c for c in _slice_panel_chunks(photo, stage1, template, panel) if c.field_key == field)
    image = _decode(photo.clean_png_bytes)
    return dict(photo=photo.source_sha256, source_sha256=photo.source_sha256, screen=stage1.screen_type,
                field=field, source_size=image.shape[1::-1], panel_box=_roi_bounds(image,stage1.lcd_box_ltrb),
                field_box=_roi_bounds(panel.display,spec.rel_box), panel_png=_clean_png(panel.display),
                field_png=chunk.chunk_png_bytes, template_revision=template.revision, rot_cw=stage1.rot_cw,
                lcd_box_ltrb=stage1.lcd_box_ltrb)


class DefaultStage2CpuProcessor:
    """Stateless implementation of the Stage 2 operations."""

    extract_lcd_panel = staticmethod(extract_lcd_panel)
    slice_chunks = staticmethod(slice_template_chunks)
    capture_review_pixels = staticmethod(capture_review_pixels)

    @staticmethod
    def compose_e1_tile_sheets(
        chunks: Sequence[FieldChunk], *, max_slots_per_sheet: int = 9, cols: int = 3,
    ) -> tuple[TileSheetBundle, ...]:
        from .svd_tile import compose_e1_tile_sheets

        return compose_e1_tile_sheets(chunks, max_slots_per_sheet=max_slots_per_sheet, cols=cols)

    @staticmethod
    def render_color_svd_diag_png(chunk_png_bytes: bytes) -> bytes:
        from .svd_tile import render_color_svd_diag_png

        return render_color_svd_diag_png(chunk_png_bytes)
