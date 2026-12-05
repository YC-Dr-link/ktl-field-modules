"""Local document cropping and measurement photo masking."""

from typing import TYPE_CHECKING
from importlib import import_module

if TYPE_CHECKING:
    from .doc_cropper import delete_preset, inspect_crop_before_ai, list_presets, save_preset
    from .lcd_processor import DefaultStage2CpuProcessor, extract_lcd_panel, slice_template_chunks
    from .svd_tile import compose_e1_tile_sheets, render_color_svd_diag_png

_MODULES = {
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
__all__ = list(_MODULES)


def __getattr__(name: str):
    # Importing the standalone contracts must not initialize the image/PDF libraries.
    if name in _MODULES:
        return getattr(import_module(_MODULES[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
