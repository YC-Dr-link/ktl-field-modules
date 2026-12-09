"""Local document cropping and measurement photo masking."""

from typing import TYPE_CHECKING
from importlib import import_module

if TYPE_CHECKING:
    from . import svd_tile
    from .doc_cropper import (
        crop_document, delete_preset, detect_cells_for_editor, inspect_crop_before_ai, list_presets, save_preset,
    )
    from .photo_masker import mask_photos
    from .lcd_processor import DefaultStage2CpuProcessor, extract_lcd_panel, slice_template_chunks
    from .svd_tile import compose_e1_tile_sheets, render_color_svd_diag_png

_MODULES = {
    "record_page_count": ".doc_cropper",
    "crop_document": ".doc_cropper",
    "detect_cells_for_editor": ".doc_cropper",
    "mask_photos": ".photo_masker",
    "list_presets": ".doc_cropper",
    "save_preset": ".doc_cropper",
    "delete_preset": ".doc_cropper",
    "inspect_crop_before_ai": ".doc_cropper",
    "DefaultStage2CpuProcessor": ".lcd_processor",
    "extract_lcd_panel": ".lcd_processor",
    "slice_template_chunks": ".lcd_processor",
    "render_color_svd_diag_png": ".svd_tile",
    "compose_e1_tile_sheets": ".svd_tile",
}
__all__ = [*_MODULES, "svd_tile"]


def __getattr__(name: str):
    # Importing the standalone contracts must not initialize the image/PDF libraries.
    if name == "svd_tile":
        return import_module(".svd_tile", __name__)
    if name in _MODULES:
        return getattr(import_module(_MODULES[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
