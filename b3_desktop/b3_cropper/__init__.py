"""Local document cropping and measurement photo masking."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .doc_cropper import delete_preset, inspect_crop_before_ai, list_presets, save_preset

__all__ = ["list_presets", "save_preset", "delete_preset", "inspect_crop_before_ai"]


def __getattr__(name: str):
    # Importing the standalone contracts must not initialize the image/PDF libraries.
    if name in __all__:
        from . import doc_cropper
        return getattr(doc_cropper, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
