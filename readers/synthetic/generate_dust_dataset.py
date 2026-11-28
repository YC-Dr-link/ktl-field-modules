"""Generate fictional BAM/MEZUS dust-monitor screens for OCR evaluation.

Run from the repository root with ``python readers/synthetic/generate_dust_dataset.py``.
Pillow is only needed when regenerating the committed synthetic samples.

Every value is made up. Each screen carries the label the reader must use (CAL MASS · ABS · Conc · mg/cm2)
next to distracting numbers (Io/I counts, Cv, AT temperature, menu numbers) so that picking the
"biggest number" fails. ``values`` is empty when the reader must leave the field blank.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

OUTPUT = Path(__file__).resolve().parent / "dust"
COUNT_PER_DEVICE = 15
SIZE = (800, 600)
SMALL_SIZE = (480, 360)
BAM_ITEMS = ("span_1", "span_film", "blank_1", "rep_1", "span_2", "blank_2", "rep_2", "meas_flow",
             "rep_3", "blank_3", "span_1", "span_film", "rep_1", "blank_1", "span_2")


def _fonts():
    return ImageFont.load_default(size=22), ImageFont.load_default(size=19), ImageFont.load_default(size=40)


def _bam_screen(title: str, rows: list[tuple[str, str]], keys: tuple[str, ...] = ("START", "STOP", "EXIT")) -> Image.Image:
    """BAM-style LCD: title, 'LABEL:  value unit' rows on one line, soft keys at the bottom of the screen,
    and the body buttons ('Data Recall' …) below the screen — those must not decide the screen type."""
    image = Image.new("RGB", SIZE, (218, 222, 216))
    draw = ImageDraw.Draw(image)
    title_font, label_font, _ = _fonts()
    row_font = ImageFont.load_default(size=26)
    draw.rounded_rectangle((92, 40, 708, 580), radius=24, fill=(150, 156, 152), outline=(25, 30, 27), width=5)
    draw.rectangle((126, 82, 674, 392), fill=(120, 214, 208), outline=(21, 33, 25), width=4)
    draw.text((300, 98), title, font=title_font, fill=(30, 50, 120))
    for row, (label, value) in enumerate(rows):
        y = 148 + row * 48
        draw.text((146, y), label, font=row_font, fill=(30, 50, 120))
        draw.text((380, y), value, font=row_font, fill=(30, 50, 120))
    for x, key in zip((146, 296, 446, 576), keys):
        draw.text((x, 352), key, font=label_font, fill=(30, 50, 120))
    for x, button in ((150, "Current"), (290, "Average"), (430, "Data Recall")):
        draw.rounded_rectangle((x, 470, x + 120, 530), radius=6, fill=(236, 236, 232), outline=(35, 40, 37), width=2)
        draw.text((x + 10, 490), button, font=label_font, fill=(35, 40, 37))
    return image


def _mezus_screen(status: str, rows: list[tuple[str, ...]]) -> Image.Image:
    """MEZUS-style touch screen: status bar (Stop / Span Test / Running) + date, 'PM Analyzer' side menu,
    white panel with rows of cells. Korean labels are left out (the default font has no Hangul, and OCR
    cannot read them on the real screen either)."""
    image = Image.new("RGB", SIZE, (214, 214, 210))
    draw = ImageDraw.Draw(image)
    title_font, label_font, _ = _fonts()
    draw.text((60, 30), "MEZUS 610", font=ImageFont.load_default(size=40), fill=(130, 30, 30))
    draw.rectangle((40, 110, 760, 560), fill=(40, 44, 48))
    draw.text((60, 120), status, font=label_font, fill=(240, 240, 240))
    draw.text((420, 120), "2026-01-02 10:20:30", font=label_font, fill=(240, 240, 240))
    draw.rectangle((620, 150, 750, 540), fill=(90, 94, 98))
    draw.text((630, 160), "PM Analyzer", font=label_font, fill=(220, 60, 60))
    draw.rectangle((56, 150, 610, 540), fill=(246, 246, 242))
    for row, cells in enumerate(rows):
        for col, cell in enumerate(cells):
            x = (80, 230, 330, 450)[col] if len(cells) <= 4 else 70 + col * 76
            draw.text((x, 170 + row * (44 if len(cells) <= 4 else 30)), cell, font=label_font, fill=(17, 22, 18))
    return image


def _bam(index: int, item: str) -> tuple[Image.Image, str, dict[str, str], list[str]]:
    counts = [("COUNT (Io):", f"{600000 + index * 7919}"), ("COUNT (I):", f"{480000 + index * 3571}")]
    if index == 1:
        rows = [*counts, ("CAL MASS m:", "0.000 mg/cm2")]
        return _bam_screen("CALIBRATION MODE", rows), "bam_calibration", {"value": "0.000"}, ["PRE_MEASURE_SCREEN"]
    if item.startswith(("span_1", "span_2", "rep_")):
        value = f"0.{800 + index * 13 % 190:03d}"
        rows = [*counts, ("CAL MASS m:", f"{value} mg/cm2")]
        return _bam_screen("CALIBRATION MODE", rows), "bam_calibration", {"value": value}, []
    if item == "span_film":
        value = f"0.{850 + index % 40:03d}"
        rows = [("SPAN CHECK:", "4 HR"), ("Cv:", "1.004"), ("ABS:", value), ("K:", "0.898")]
        return _bam_screen("CALIBRATE SETUP", rows, ("SAVE", "", "", "EXIT")), "bam_setup", {"value": value}, []
    if item.startswith("blank_"):
        value = f"-0.00{index % 9 + 1}"
        rows = [("26/01/02", f"0{index % 3}:00"), (f"Conc {value}", "mg/m3  Qtot 0.700"), ("6 AT", f"24.{index % 10} C")]
        return _bam_screen("", rows, ("NEXT", "PREV", "SELECT DAY", "EXIT")), "bam_recall", {"value": value}, []
    rows = [("FLOW RATE:", "16.7"), ("AT:", "24.6")]
    return _bam_screen("OPERATE", rows, ("", "", "", "EXIT")), "unknown", {}, ["UNKNOWN_SCREEN"]


def _mezus(index: int) -> tuple[Image.Image, str, dict[str, str], list[str]]:
    value = f"0.{810 + index * 11 % 150:03d}"
    zero, span = f"{1100000 + index * 977}", f"{880000 + index * 613}"
    if index % 5 == 2:     # span test still running: '>>>' on the current step, the list is still 0.000
        rows = [("1.", "", "DONE"), ("2.", "count", zero), ("3.", "", "DONE"), (">>> 4.", "count", "1718"),
                ("5.", "mg/cm2", value), ("(", f"{value}, 0.000, 0.000, 0.000, 0.000 )")]
        return _mezus_screen("Span Test", rows), "mezus_span_running", {}, ["PRE_MEASURE_SCREEN"]
    if index % 5 == 4:     # data table: hour headers + many numbers (2nd phase) → blank
        rows = [("", "00h", "01h", "02h", "03h", "04h", "05h")]
        rows += [(f"{m:02d}", *(f"{(m + h * 3 + index) % 20 / 10:.1f}" for h in range(6))) for m in range(0, 60, 5)]
        return _mezus_screen("Running", rows), "mezus_table", {}, ["MULTI_VALUE_SCREEN"]
    rows = [("1.", "", ""), ("2.", "count", zero), ("3.", "", ""), ("4.", "count", span), ("5.", "mg/cm2", value),
            ("(", f"{value}, 0.{900 + index:03d}, 0.493, 0.{905 + index:03d}, {value} )")]
    return _mezus_screen("Stop", rows), "mezus_span", {"value": value}, []


def _distort(image: Image.Image, index: int, rng: random.Random) -> tuple[Image.Image, list[str]]:
    size = image.size
    applied: list[str] = []
    if index % 7 in (1, 2):
        image = image.rotate(rng.choice((-2, -1, 1, 2)), resample=Image.Resampling.BICUBIC, fillcolor=(216, 219, 214))
        applied.append("rotation")
    if index % 5 == 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        applied.append("blur")
    if index % 4 == 0:
        image = ImageEnhance.Contrast(image).enhance(0.9)
        applied.append("low_contrast")
    if index % 6 == 0:
        overlay = Image.new("RGBA", size, (255, 255, 255, 0))
        ImageDraw.Draw(overlay).polygon(((470, 120), (590, 120), (430, 420), (335, 420)), fill=(255, 255, 255, 36))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        applied.append("reflection")
    if index % 3 == 0:
        import numpy as np

        pixels = np.asarray(image).astype(np.int16)
        noise = np.random.default_rng(20261106 + index).normal(0, 3, pixels.shape)
        image = Image.fromarray((pixels + noise).clip(0, 255).astype("uint8"))
        applied.append("noise")
    return image, applied


def generate() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for old in OUTPUT.glob("dust_*"):
        old.unlink()
    for model_index, model in enumerate(("bam1020", "mezus610")):
        for index in range(1, COUNT_PER_DEVICE + 1):
            rng = random.Random(2026110600 + model_index * 100 + index)
            item = BAM_ITEMS[index - 1] if model == "bam1020" else ("span_film", "span_1", "span_2")[index % 3]
            image, screen, values, warnings = _bam(index, item) if model == "bam1020" else _mezus(index)
            image, distortions = _distort(image, index, rng)
            if index == COUNT_PER_DEVICE:      # too small to read → blank
                image, screen, values, warnings = image.resize(SMALL_SIZE), "small", {}, ["IMAGE_TOO_SMALL"]
            stem = f"dust_{model}_{index:03d}"
            image.save(OUTPUT / f"{stem}.jpg", format="JPEG", quality=94, optimize=True)
            answer = {"reader": "dust", "item": item, "model": model, "screen": screen, "values": values,
                      "warnings": warnings, "distortions": distortions}
            (OUTPUT / f"{stem}.json").write_text(
                json.dumps(answer, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
