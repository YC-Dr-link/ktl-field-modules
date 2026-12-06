"""Offline text recognition for document cell crops."""

from .engine import OCRError, OnnxLocalOCREngine, tight_crop

__all__ = ["OnnxLocalOCREngine", "OCRError", "tight_crop"]
