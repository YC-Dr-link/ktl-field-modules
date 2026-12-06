"""All pixels and metadata are generated locally for each pytest run."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest


SIZE = (1240, 1754)
TOP = (118, 238, 1122, 606)
BOTTOM = (118, 790, 1122, 1562)
KEYS = ("maker", "device_name", "model_code", "approval_no",
        "approval_date", "serial_no", "acquisition_date")
ROWS = ((220, 30, 30), (30, 200, 30), (210, 170, 25), (135, 80, 32),
        (50, 140, 195), (30, 60, 230), (140, 45, 180))
LABEL, DATE, PRIVATE = (0, 180, 165), (245, 125, 14), (230, 0, 230)
HEADER = (65, 75, 85)
BOTTOM_X = (0, .18, .344, .508, .672, .836, 1)
BOTTOM_Y = (0, *(.115 + i * (.885 / 11) for i in range(12)))


def _grid(draw, box, x_fractions, y_fractions):
    x0, y0, x1, y1 = box
    xs = [round(x0 + t * (x1 - x0)) for t in x_fractions]
    ys = [round(y0 + t * (y1 - y0)) for t in y_fractions]
    for x in xs:
        draw.line((x, y0, x, y1), fill="black", width=3)
    for y in ys:
        draw.line((x0, y, x1, y), fill="black", width=3)
    return xs, ys


@pytest.fixture(scope="session")
def record():
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    xs, ys = _grid(draw, TOP, (0, .29, 1), [i / 7 for i in range(8)])
    cx = (xs[1] + xs[2]) // 2
    for color, top, bottom in zip(ROWS, ys, ys[1:]):
        cy = (top + bottom) // 2
        draw.rectangle((cx-40, cy-8, cx+40, cy+8), fill=color)
        # Narrow guards approach the real dividers, beyond the central markers.
        draw.rectangle((xs[1]-30, top+3, xs[1]-3, bottom-3), fill=LABEL)
        for y in (top+3, bottom-5):
            draw.rectangle((cx+150, y, cx+170, y+2), fill=color)
    xs, ys = _grid(draw, BOTTOM, BOTTOM_X, BOTTOM_Y)
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        color = DATE if row else HEADER
        cy = (top + bottom) // 2
        draw.rectangle((xs[0]+20, cy-8, xs[1]-20, cy+8), fill=color)
        if not row:
            draw.rectangle((xs[0]+10, bottom-6, xs[1]-12, bottom-3), fill=HEADER)
        for left, right in zip(xs[1:], xs[2:]):
            draw.rectangle((left+3, top+4, left+7, bottom-4), fill=PRIVATE)
            draw.rectangle((left+20, cy-8, right-20, cy+8), fill=PRIVATE)
    return image


@pytest.fixture
def save_record(tmp_path, record):
    def save(image=None, name="synthetic.png"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        (record if image is None else image).save(path)
        return path
    return save


@pytest.fixture
def scan_variant(record):
    def transform(dx, dy, angle, scale):
        w, h = record.size
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        matrix[:, 2] += [dx * w, dy * h]
        shifted = cv2.warpAffine(np.asarray(record), matrix, (w, h), borderValue=(255, 255, 255))
        scaled = cv2.resize(shifted, (round(w * scale), round(h * scale)),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        return Image.fromarray(scaled)
    return transform


@pytest.fixture
def pdf_record(tmp_path, record):
    path = tmp_path / "합성_다중.pdf"
    pages = [Image.new("RGB", SIZE, "white"), record.transpose(Image.Transpose.ROTATE_180)]
    record.save(path, "PDF", resolution=150, save_all=True, append_images=pages,
                quality=98, subsampling=0)
    return path


@pytest.fixture
def make_photo(tmp_path):
    def make(name, size=(480, 320), *, stamp=None, orientation=None, metadata=False):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        image = Image.new("RGB", size, (54, 87, 125))
        draw = ImageDraw.Draw(image)
        draw.rectangle((w//3, h//3, w*2//3, h*2//3), fill=(185, 190, 72))
        for x in range(9, w//3, 11):
            draw.rectangle((x, int(h*.92), x+4, int(h*.96)), fill="white")
        exif = Image.Exif()
        opts = {}
        if stamp:
            exif[0x8769] = {36867: stamp}  # Real nested Exif IFD, not an IFD0 shortcut.
        if orientation:
            exif[274] = orientation
        if metadata:
            exif[315] = "SYNTH-ARTIST"
            exif[270] = "SYNTH-DESCRIPTION"
            exif[0x8825] = {1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0),
                            27: b"ASCII\0\0\0SYNTH-GPS"}
            opts["icc_profile"] = b"SYNTH-ICC"
            opts["comment"] = b"SYNTH-COMMENT"
        image.save(path, "JPEG", quality=95, exif=exif, **opts)
        return path
    return make


def rgb(data):
    with Image.open(BytesIO(data)) as image:
        return np.array(image.convert("RGB"))


def assert_clean_png(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks = []
    pos = 8
    while pos < len(data):
        length = int.from_bytes(data[pos:pos+4], "big")
        chunks.append(data[pos+4:pos+8])
        pos += 12 + length
    assert pos == len(data)
    assert chunks[0] == b"IHDR" and chunks[-1] == b"IEND"
    assert chunks[1:-1] and set(chunks[1:-1]) == {b"IDAT"}
    with Image.open(BytesIO(data)) as image:
        assert len(image.getexif()) == 0
        assert image.info == {}
