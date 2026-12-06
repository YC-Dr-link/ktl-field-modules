"""Recognize a single line of text in a local document cell."""

import math
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from b3_cropper.contracts import B3Error, LocalCrop, ValueStatus


class OCRError(B3Error):
    """Local ONNX OCR initialization or crop decoding error."""


LocalOCRError = OCRError


def tight_crop(bgr_image: np.ndarray, *, pad: int = 6) -> np.ndarray | None:
    """Return the padded ink bounds in the original image, or None for a blank."""
    if not (isinstance(bgr_image, np.ndarray) and bgr_image.ndim in (2, 3)
            and bgr_image.shape[0] > 0 and bgr_image.shape[1] > 0
            and (bgr_image.ndim == 2 or bgr_image.shape[2] in (3, 4))):
        raise LocalOCRError("INVALID_IMAGE", "Expected non-empty 2D or 3/4-channel image")
    height, width = bgr_image.shape[:2]
    gray = bgr_image if bgr_image.ndim == 2 else cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    edge = 2 if min(height, width) > 12 else 0
    roi = gray[edge : height - edge, edge : width - edge]
    if int(roi.max()) - int(roi.min()) < 25:
        return None

    _, ink = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if cv2.countNonZero(ink) > 0.6 * ink.size:
        return None

    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    components = stats[1:]  # The first bounding box describes the background.
    components = components[components[:, cv2.CC_STAT_AREA] >= 3]
    if not len(components):
        return None
    left, top, widths, heights = components[:, :4].T
    x0, y0 = edge + int(left.min()), edge + int(top.min())
    x1, y1 = edge + int((left + widths).max()), edge + int((top + heights).max())
    if y1 - y0 < 4:
        return None
    return bgr_image[
        max(0, y0 - pad) : min(height, y1 + pad),
        max(0, x0 - pad) : min(width, x1 + pad),
    ]


def _viterbi_end(scores_win: np.ndarray, token_ids: list[int]) -> int | None:
    """Find the best ending frame for an edge-anchored CTC target."""
    if not token_ids or len(scores_win) < len(token_ids):
        return None
    peaks = scores_win[:, token_ids].max(axis=0)
    if any(float(peak) < 0.02 for peak in peaks):
        return None

    # Interleave blanks with target tokens, ending on the last target token.
    states = np.zeros(2 * len(token_ids), dtype=np.intp)
    states[1::2] = token_ids
    emissions = scores_win[:, states]
    log_probs = np.full(emissions.shape, -np.inf, dtype=np.float64)
    np.log(emissions, out=log_probs, where=emissions > 0)
    can_skip = (states[2:] != 0) & (states[2:] != states[:-2])
    previous = np.full(len(states), -np.inf)
    previous[0] = 0.0
    ends = np.empty(len(scores_win))
    for t, frame in enumerate(log_probs):
        best = previous.copy()  # Stay, advance one state, or skip an intervening blank.
        best[1:] = np.maximum(best[1:], previous[:-1])
        np.maximum(best[2:], previous[:-2], out=best[2:], where=can_skip)
        previous = best + frame
        ends[t] = previous[-1]
    end = int(ends.argmax())
    return end if np.isfinite(ends[end]) else None


def _ink_runs(line: np.ndarray) -> list[tuple[int, int]]:
    gray = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    columns = mask.any(axis=0)
    edges = np.flatnonzero(np.diff(columns, prepend=False, append=False)).tolist()
    return list(zip(edges[::2], edges[1::2]))


class OnnxLocalOCREngine:
    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        intra_threads: int = 2,
        min_confidence: float = 0.85,
    ) -> None:
        if type(intra_threads) is not int or intra_threads < 1:
            raise LocalOCRError("INVALID_CONFIG", "intra_threads must be a positive integer")
        if not (0.0 <= min_confidence <= 1.0):
            raise OCRError("INVALID_CONFIG", "Expected confidence in [0, 1].")
        if model_path is None:
            model_path = os.environ.get("B3_OCR_MODEL_PATH", "").strip() or (
                Path(__file__).with_name("models") / "korean_PP-OCRv5_rec_mobile.onnx"
            )
        path = Path(model_path)
        if not path.is_file():
            raise OCRError("MODEL_NOT_FOUND", f"OCR model file not found: {path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_threads
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name
            characters = self._session.get_modelmeta().custom_metadata_map.get("character")
        except Exception as exc:
            raise OCRError("INVALID_MODEL", f"Cannot load OCR model: {path.name}") from exc
        if not characters or not characters.strip():
            raise OCRError("INVALID_MODEL", "OCR model has no character dictionary.")
        self._characters = ["blank", *characters.splitlines(), " "]
        self._char_ids = {ch: i for i, ch in enumerate(self._characters) if i > 0}
        self.min_confidence = min_confidence

    def _infer_ctc(self, bgr: np.ndarray) -> tuple[str, float, np.ndarray, int, int]:
        height, width = bgr.shape[:2]
        ratio = width / float(height)
        image_height = 48
        image_width = int(image_height * max(320.0 / image_height, ratio))
        resized_width = min(image_width, math.ceil(image_height * ratio))
        resized = cv2.resize(bgr, (resized_width, image_height)).astype(np.float32)
        normalized = (resized.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
        tensor = np.zeros((1, 3, image_height, image_width), dtype=np.float32)
        tensor[0, :, :, :resized_width] = normalized

        (predictions,) = self._session.run([self._output_name], {self._input_name: tensor})
        scores = predictions[0]
        indices = scores.argmax(axis=1)
        probabilities = scores.max(axis=1)
        # Collapse repeats before removing blanks so a blank can separate identical letters.
        keep = indices != 0
        keep[1:] &= indices[1:] != indices[:-1]
        tokens = [self._characters[i] for i in indices[keep]]
        confidence = min(
            (float(p) for ch, p in zip(tokens, probabilities[keep]) if ch != " "),
            default=0.0,
        )
        return "".join(tokens).strip(), confidence, scores, image_width, resized_width

    def _recognize_bgr(self, bgr: np.ndarray) -> tuple[str, float]:
        text, confidence, *_ = self._infer_ctc(bgr)
        return text, confidence

    def _affix_cut(
        self, scores: np.ndarray, affix: str, runs: list[tuple[int, int]],
        step_px: float, glyph_height: int, *, from_right: bool = False,
    ) -> int | None:
        if not affix or len(runs) < 2:
            return None
        target = affix[::-1] if from_right else affix
        try:
            token_ids = [self._char_ids[ch] for ch in target]
        except KeyError:
            return None
        window = scores[::-1] if from_right else scores
        end = _viterbi_end(window[:max(10, 5 * len(target) + 4)], token_ids)
        if end is None:
            return None

        if from_right:
            # Reflect both the original-frame interval and ink runs about x=0.
            # In these coordinates the suffix is a prefix, including split Hangul strokes.
            frame = len(scores) - 1 - end
            lo, hi = -(frame + 1) * step_px, -frame * step_px
            runs = [(-b, -a) for a, b in reversed(runs)]
        else:
            lo, hi = end * step_px, (end + 1) * step_px
        hits = [i for i, (a, b) in enumerate(runs) if a < hi and lo < b]
        if not hits:
            hits = [min(range(len(runs)), key=lambda i: abs(sum(runs[i]) - (lo + hi)))]
        start = runs[hits[0]][0]
        last = hits[-1]
        if "가" <= target[-1] <= "힣":
            while last + 1 < len(runs):
                a, b = runs[last + 1]
                if b - start > 1.02 * glyph_height or a - runs[last][1] > 0.28 * glyph_height:
                    break
                last += 1
        if last + 1 == len(runs):
            return None
        cut = runs[last][1]
        return -cut if from_right else cut

    def _read_line(self, line: np.ndarray, prefix: str, suffix: str) -> tuple[str, float]:
        clean_prefix = "".join(prefix.split())
        clean_suffix = "".join(suffix.split())
        if not (clean_prefix or clean_suffix):
            return self._recognize_bgr(line)

        text, confidence, scores, image_width, resized_width = self._infer_ctc(line)
        height, width = line.shape[:2]
        frames = len(scores)
        valid_frames = max(1, min(frames, math.ceil(frames * resized_width / image_width)))
        valid_scores = scores[:valid_frames]
        step_px = (image_width / frames) * (width / resized_width)
        glyph_height = max(8, height - 12)
        runs = _ink_runs(line)
        left = self._affix_cut(valid_scores, clean_prefix, runs, step_px, glyph_height)
        right = self._affix_cut(valid_scores, clean_suffix, runs, step_px, glyph_height,
                                from_right=True)
        if left is not None and right is not None and right <= left:
            right = None
        if left is None and right is None:
            return text, confidence

        padded = cv2.copyMakeBorder(line[:, left:right], 0, 0, 8, 8, cv2.BORDER_CONSTANT,
                                    value=(255, 255, 255))
        body = tight_crop(padded)
        if body is None:
            return text, confidence
        body_text, body_confidence = self._recognize_bgr(body)
        if not body_text:
            return text, confidence
        prefix_text = prefix if left is not None else ""
        suffix_text = suffix if right is not None else ""
        return prefix_text + body_text + suffix_text, body_confidence

    def read_crops(
        self,
        crops: tuple[LocalCrop, ...],
        *,
        only: set[str] | None = None,
        exclude: set[str] | None = None,
    ) -> dict[str, tuple[str, ValueStatus]]:
        results: dict[str, tuple[str, ValueStatus]] = {}
        for crop in crops:
            key = crop.field_key
            if (only is not None and key not in only) or (exclude is not None and key in exclude):
                continue

            if not crop.png_bytes:
                raise OCRError("INVALID_CROP_IMAGE", "Empty crop image.")
            try:
                bgr = cv2.imdecode(np.frombuffer(crop.png_bytes, np.uint8), cv2.IMREAD_COLOR)
            except cv2.error as exc:
                raise OCRError("INVALID_CROP_IMAGE", "Cannot decode crop image.") from exc
            if bgr is None:
                raise OCRError("INVALID_CROP_IMAGE", "Cannot decode crop image.")
            line = tight_crop(bgr)
            if line is None:
                results[key] = ("", "needs_check")
                continue

            text, confidence = self._read_line(line, crop.strip_prefix, crop.strip_suffix)
            status: ValueStatus = "auto" if text and confidence >= self.min_confidence else "needs_check"
            results[key] = (text, status)
        return results
