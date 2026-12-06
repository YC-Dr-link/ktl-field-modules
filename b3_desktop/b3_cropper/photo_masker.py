"""Mask oriented photos in memory and order them by capture time."""

from collections.abc import Iterable
from datetime import datetime
import hashlib
from io import BytesIO
import math
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from .contracts import CropError, MaskedBatch, SafeImage, _read_preset, _relative_box

_FILENAME_TIME = re.compile(r"(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})")


def _capture_time(image, path, mtime):
    exif = image.getexif()
    for raw in (exif.get_ifd(0x8769).get(36867), exif.get(36867)):
        if isinstance(raw, bytes):
            raw = raw.decode("ascii", errors="replace")
        if isinstance(raw, str):
            try:
                return datetime.strptime(raw.strip("\0 "), "%Y:%m:%d %H:%M:%S")
            except ValueError:
                pass
    match = _FILENAME_TIME.search(path.stem)
    if match:
        try:
            return datetime(*(int(value) for value in match.groups()))
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime)


def _photo_masks(preset_path):
    preset = _read_preset("photo_mask.json", preset_path)
    try:
        return {name: _relative_box(preset[name]["rel_mask"]) for name in ("landscape", "portrait")}
    except (KeyError, TypeError) as exc:
        raise CropError("INVALID_PRESET", "Missing photo mask definition") from exc


def _masked_photo(path, masks):
    try:
        with path.open("rb") as stream:
            mtime = os.fstat(stream.fileno()).st_mtime
            raw = stream.read()
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(BytesIO(raw)) as image:
            captured = _capture_time(image, path, mtime)
            pixels = np.array(ImageOps.exif_transpose(image).convert("RGB"), copy=True)
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise CropError("INVALID_PHOTO", f"Could not read photo {path.name}") from exc
    h, w = pixels.shape[:2]
    left, top, right, bottom = masks["landscape" if w >= h else "portrait"]
    # Round outward to cover each pixel touched by the watermark box.
    pixels[math.floor(top*h):math.ceil(bottom*h), math.floor(left*w):math.ceil(right*w)] = 0
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return captured, digest, buf.getvalue()


def mask_photos(paths: Iterable[str | Path], preset_path: str | Path | None = None) -> MaskedBatch:
    """Return clean PNGs in capture order. The mtime fallback uses local wall time."""
    masks = _photo_masks(preset_path)
    items = []
    names = set()
    for value in paths:
        path = Path(value)
        if path.name in names:
            raise CropError("DUPLICATE_NAME", f"Ambiguous source filename {path.name}")
        captured, digest, png = _masked_photo(path, masks)
        names.add(path.name)
        items.append((captured, path.name, digest, png))
    if not items:
        raise CropError("EMPTY_BATCH", "At least one photo is required")
    items.sort(key=lambda item: (item[0], item[1]))
    screens = []
    hashes = {}
    for index, (_, name, digest, data) in enumerate(items):
        screens.append(SafeImage(f"screen_{index:02d}", data, digest))
        hashes[name] = digest
    first = items[0][0]
    return MaskedBatch(first.date().isoformat(), first.strftime("%Y%m%d%H%M%S"), tuple(screens), hashes)
