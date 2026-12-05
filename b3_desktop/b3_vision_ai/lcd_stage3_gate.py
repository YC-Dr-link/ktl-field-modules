"""Blind E1 quality checks on the active slots of a diagnostic tile sheet."""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from b3_cropper.contracts import (
    DefectType, GateVerdict, GateVerdictCode, SafeImage, Stage3EnginePreset, TileSheetBundle,
)

from .client import _ReadCall, _schema, validate_safe_image
from .harness import HarnessPolicy


@dataclass(frozen=True)
class Stage3Config:
    preset: Stage3EnginePreset = "sol_medium"
    model: str = "gpt-6.2-sol"
    reasoning_effort: str = "medium"
    thinking_level: str = "low"
    image_detail: str = "high"
    temperature: float = 0.0
    max_output_tokens: int = 2000

    def __post_init__(self) -> None:
        if type(self.max_output_tokens) is not int or not 1600 <= self.max_output_tokens <= 3000:
            raise ValueError("max_output_tokens must be an integer in 1600..3000.")

    @classmethod
    def from_preset(cls, preset: Stage3EnginePreset) -> "Stage3Config":
        if preset == "sol_medium":
            return SOL_MEDIUM_STAGE3_CONFIG
        if preset == "gemini_flash_low":
            return GEMINI_FLASH_LOW_STAGE3_CONFIG
        raise ValueError("Unknown Stage 3 engine preset.")


SOL_MEDIUM_STAGE3_CONFIG = Stage3Config()
GEMINI_FLASH_LOW_STAGE3_CONFIG = Stage3Config(
    preset="gemini_flash_low", model="gemini-3.8-flash", reasoning_effort="low",
    thinking_level="low", max_output_tokens=2000,
)


@dataclass(frozen=True)
class Stage3TransportRequest:
    config: Stage3Config
    prompt: str
    sheet_png_bytes: bytes
    json_schema: dict[str, object]


Stage3TransportFn = Callable[[Stage3TransportRequest], dict[str, object]]


@runtime_checkable
class Stage3QualityGate(Protocol):
    def evaluate_sheets(self, sheets: Sequence[TileSheetBundle]) -> dict[str, GateVerdict]: ...


_FAIL_CODES: dict[DefectType, GateVerdictCode] = {
    "ghost_or_faded": "fail_ghost_or_faded",
    "blur_smear": "fail_blur_smear",
    "glare_or_cutoff": "fail_glare_or_cutoff",
}
_DEFECTS = ("none", *_FAIL_CODES)


def _unverified(chunk_id: str) -> GateVerdict:
    return GateVerdict(chunk_id, "FAIL", "ghost_or_faded", "unverified")


def _verdict_from_item(chunk_id: str, item: object) -> GateVerdict:
    if not isinstance(item, dict):
        return _unverified(chunk_id)
    decision, defect = item.get("decision"), item.get("defect_type")
    if type(decision) is not str or decision not in ("PASS", "FAIL"):
        return _unverified(chunk_id)
    if type(defect) is not str or defect not in _DEFECTS:
        return _unverified(chunk_id)
    if decision == "PASS" and defect == "none":
        return GateVerdict(chunk_id, "PASS", "none", "pass")
    if defect == "none":
        defect = "ghost_or_faded"
    return GateVerdict(chunk_id, "FAIL", defect, _FAIL_CODES[defect])


def _sheet_verdicts(sheet: TileSheetBundle, response: object) -> dict[str, GateVerdict]:
    if not isinstance(response, dict) or not isinstance(response.get("items"), list):
        raise ValueError("Expected an items array.")

    # A second occurrence invalidates the slot regardless of either item's decision.
    by_slot = {}
    for item in response["items"]:
        if isinstance(item, dict) and type(item.get("slot")) is str:
            slot = item["slot"]
            by_slot[slot] = None if slot in by_slot else item
    # An ambiguous local slot also cannot identify a particular chunk.
    seen = set()
    for slot, _ in sheet.slot_to_chunk_id:
        if slot in seen:
            by_slot[slot] = None
        seen.add(slot)
    return {chunk: _verdict_from_item(chunk, by_slot.get(slot))
            for slot, chunk in sheet.slot_to_chunk_id}


def _request(config: Stage3Config, png: bytes, active_slots: Sequence[str],
             hint: str) -> Stage3TransportRequest:
    prompt = (
        "Do NOT read, decode, or transcribe any text or digits. "
        f"Each active slot ({', '.join(active_slots)}) shows "
        "[TOP: original 88px color patch | BOTTOM: Color-SVD 4-Band ink-strength matrix map "
        "(white <0.18, orange 0.18..0.58, violet 0.58..0.78, dark navy >=0.78)] at 1:1 scale. "
        "Judge ONLY the main central numeric/symbol row. Thin orange/violet rims on uniform "
        "dot-matrix dots or clipped edge unit/menu labels are normal (PASS). Output FAIL if ANY "
        "main character has ghost_or_faded, blur_smear, or glare_or_cutoff. "
        "Return exactly one item per active slot, with defect_type none for PASS."
    )
    item_schema = _schema({
        "slot": {"type": "string", "enum": list(active_slots)},
        "decision": {"type": "string", "enum": ["PASS", "FAIL"]},
        "defect_type": {"type": "string", "enum": list(_DEFECTS)},
    })
    schema = _schema({"items": {"type": "array", "items": item_schema}})
    return Stage3TransportRequest(config, prompt + hint, png, schema)


def _validated_image(sheet: TileSheetBundle) -> SafeImage:
    return validate_safe_image(SafeImage(sheet.sheet_id, sheet.sheet_png_bytes, "0" * 64))


class AdapterStage3QualityGate:
    def __init__(self, transport: Stage3TransportFn, *, config: Stage3Config | None = None,
                 policy: HarnessPolicy | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.transport = transport
        self.config = config or SOL_MEDIUM_STAGE3_CONFIG
        self.policy = policy or HarnessPolicy()
        self._sleep = sleep_fn

    def _evaluate(self, sheet: TileSheetBundle, image: SafeImage) -> dict[str, GateVerdict]:
        slots = list(dict(sheet.slot_to_chunk_id))
        if not slots:
            return {}

        def send(hint: str) -> dict[str, object]:
            request = _request(self.config, image.clean_png_bytes, slots, hint)
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(self.transport, request)
                return future.result(timeout=self.policy.timeout_sec)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        try:
            call = _ReadCall(image, self.policy, self._sleep)
            return call.read(send, lambda response: _sheet_verdicts(sheet, response))
        except Exception:
            return {chunk: _unverified(chunk) for _, chunk in sheet.slot_to_chunk_id}

    def evaluate_sheets(self, sheets: Sequence[TileSheetBundle]) -> dict[str, GateVerdict]:
        sheets = tuple(sheets)
        images = tuple(_validated_image(sheet) for sheet in sheets)
        results = {}
        if self.policy.max_workers > 1 and len(sheets) > 1:
            with ThreadPoolExecutor(max_workers=self.policy.max_workers) as pool:
                for verdicts in pool.map(self._evaluate, sheets, images):
                    results.update(verdicts)
        else:
            for sheet, image in zip(sheets, images):
                results.update(self._evaluate(sheet, image))
        return results


class FakeStage3QualityGate:
    def __init__(self, verdicts_by_chunk: dict[str, GateVerdict] | None = None, *,
                 errors_by_sheet: dict[str, Exception] | None = None) -> None:
        self.verdicts_by_chunk = verdicts_by_chunk if verdicts_by_chunk is not None else {}
        self.errors_by_sheet = errors_by_sheet if errors_by_sheet is not None else {}

    def evaluate_sheets(self, sheets: Sequence[TileSheetBundle]) -> dict[str, GateVerdict]:
        sheets = tuple(sheets)
        for sheet in sheets:
            _validated_image(sheet)
        results = {}
        for sheet in sheets:
            if sheet.sheet_id in self.errors_by_sheet:
                raise self.errors_by_sheet[sheet.sheet_id]
            for _, chunk in sheet.slot_to_chunk_id:
                results[chunk] = self.verdicts_by_chunk.get(chunk, GateVerdict(chunk, "PASS", "none", "pass"))
        return results
