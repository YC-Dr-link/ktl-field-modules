"""Local inspection CLI. Overlays and local crops can contain private pixels."""

import argparse
from contextlib import closing
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2

from .doc_cropper import _crop_page, _doc_preset, _png, _read_pages


def _file_stem(index, label):
    return f"{index:02d}_" + re.sub(r"[^\w-]", "_", label)


def save_debug(input_path: str | Path, output_dir: str | Path, preset_path=None):
    """Write one new directory per page; keep completed page directories intact."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    preset = _doc_preset(preset_path)
    with closing(_read_pages(input_path)) as pages:
        for index, source, digest in pages:
            outlines = []
            bundle = _crop_page(source, index, digest, preset, outlines)
            target = output / f"page_{index:03d}"
            if target.exists():
                raise FileExistsError(f"Choose a new output directory: {target} exists")
            with TemporaryDirectory(dir=output) as temp:
                stage = Path(temp)
                for subdir in ("local", "ai"):
                    (stage / subdir).mkdir()
                for i, crop in enumerate(bundle.local_crops):
                    (stage / "local" / (_file_stem(i, crop.field_key) + ".png")).write_bytes(crop.png_bytes)
                for i, crop in enumerate(bundle.ai_crops):
                    (stage / "ai" / (_file_stem(i, crop.tag) + ".png")).write_bytes(crop.clean_png_bytes)
                overlay = source.copy()
                for key, route, quad in outlines:
                    color = (30, 150, 30) if route == "local" else (240, 90, 20)
                    cv2.polylines(overlay, [quad], True, color, 3, cv2.LINE_AA)
                    cv2.putText(overlay, key, tuple(quad[0]), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, color, 2, cv2.LINE_AA)
                if bundle.warnings:
                    cv2.putText(overlay, " ".join(bundle.warnings), (10, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 200), 2)
                (stage / "overlay.png").write_bytes(_png(overlay))
                stage.rename(target)
            print(f"Page {index + 1}: {target} ({', '.join(bundle.warnings) or 'OK'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--preset", type=Path)
    args = parser.parse_args()
    save_debug(args.input_file, args.output_directory, args.preset)


if __name__ == "__main__":
    main()
