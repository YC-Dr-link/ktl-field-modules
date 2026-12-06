"""Blind E1 quality checks on the active slots of a diagnostic tile sheet."""

import re
import struct
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from b3_cropper.contracts import (
    GateVerdict, SafeImage, Stage3EnginePreset, TileSheetBundle,
)

from .client import VisionError, _ReadCall, _schema, validate_safe_image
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


_FAIL_CODES = {
    "ghost_or_faded": "fail_ghost_or_faded",
    "blur_smear": "fail_blur_smear",
    "glare_or_cutoff": "fail_glare_or_cutoff",
}
_DEFECTS = ("none", *_FAIL_CODES)


def _unverified(chunk_id: str) -> GateVerdict:
    return GateVerdict(chunk_id, "FAIL", "ghost_or_faded", "unverified")


def _verdict_from_item(chunk_id: str, item: object) -> GateVerdict:
    if not isinstance(item, dict) or set(item) != {"slot", "decision", "defect_type"}:
        return _unverified(chunk_id)
    decision, defect = item["decision"], item["defect_type"]
    if type(decision) is not str or decision not in ("PASS", "FAIL"):
        return _unverified(chunk_id)
    if type(defect) is not str or defect not in _DEFECTS:
        return _unverified(chunk_id)
    if decision == "PASS" and defect == "none":
        return GateVerdict(chunk_id, "PASS", "none", "pass")
    if defect == "none":
        defect = "ghost_or_faded"
    return GateVerdict(chunk_id, "FAIL", defect, _FAIL_CODES[defect])


def _sheet_verdicts(active: dict[str, str], response: object) -> dict[str, GateVerdict]:
    if not isinstance(response, dict) or set(response) != {"items"} or not isinstance(response["items"], list):
        raise ValueError("Expected an items array.")

    # A second occurrence invalidates the slot regardless of either item's decision.
    by_slot = {}
    for item in response["items"]:
        if isinstance(item, dict) and type(item.get("slot")) is str and item["slot"] in active:
            slot = item["slot"]
            by_slot[slot] = None if slot in by_slot else item
    return {chunk: _verdict_from_item(chunk, by_slot.get(slot))
            for slot, chunk in active.items()}


def _request(config: Stage3Config, png: bytes, active_slots: Sequence[str],
             hint: str) -> Stage3TransportRequest:
    prompt = (
        "Do NOT read, decode, or transcribe any text or digits. "
        f"Each active slot ({', '.join(active_slots)}) shows "
        "[TOP: original 88px color patch | BOTTOM: Color-SVD 4-Band ink-strength matrix map "
        "(white <0.18, orange 0.18..0.58, violet 0.58..0.78, dark navy >=0.78)] at 1:1 scale. "
        "Judge ONLY the main central numeric/symbol row. Thin orange/violet rims on uniform "
        "dot-matrix dots or clipped edge unit/menu labels are normal (PASS). Output FAIL if ANY "
        "main character has ghost_or_faded, blur_smear, or glare_or_cutoff.\n"
        "Black-and-yellow diagonal hatching marks saturated, unobservable pixels. "
        "FAIL for glare_or_cutoff only when hatching obscures a main digit or symbol stroke.\n"
        "Ignore hatching on the background or peripheral labels.\n"
        "Return exactly one item per active slot, with defect_type none for PASS."
    )
    item_schema = _schema({
        "slot": {"type": "string", "enum": list(active_slots)},
        "decision": {"type": "string", "enum": ["PASS", "FAIL"]},
        "defect_type": {"type": "string", "enum": list(_DEFECTS)},
    })
    schema = _schema({"items": {"type": "array", "items": item_schema}})
    return Stage3TransportRequest(config, prompt + hint, png, schema)


# FIPS 180-4 SHA-256 round constants. This package's import boundary excludes hashlib.
_SHA256_ROUNDS = (
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
)


def _rotate_right(word: int, bits: int) -> int:
    return (word >> bits) | ((word << (32 - bits)) & 0xffffffff)


def _sheet_sha256(data: bytes) -> str:
    state = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
             0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)
    padding = b"\x80" + bytes((55 - len(data)) % 64) + struct.pack(">Q", len(data) * 8)
    for block in struct.iter_unpack(">16I", data + padding):
        words = list(block)
        for i in range(16, 64):
            x, y = words[i - 15], words[i - 2]
            sigma0 = _rotate_right(x, 7) ^ _rotate_right(x, 18) ^ (x >> 3)
            sigma1 = _rotate_right(y, 17) ^ _rotate_right(y, 19) ^ (y >> 10)
            words.append((words[i - 16] + sigma0 + words[i - 7] + sigma1) & 0xffffffff)

        a, b, c, d, e, f, g, h = state
        for constant, word in zip(_SHA256_ROUNDS, words):
            sum1 = _rotate_right(e, 6) ^ _rotate_right(e, 11) ^ _rotate_right(e, 25)
            choose = (e & f) ^ (~e & g)
            temp1 = h + sum1 + choose + constant + word
            sum0 = _rotate_right(a, 2) ^ _rotate_right(a, 13) ^ _rotate_right(a, 22)
            majority = (a & b) ^ (a & c) ^ (b & c)
            a, b, c, d, e, f, g, h = ((temp1 + sum0 + majority) & 0xffffffff, a, b, c,
                                      (d + temp1) & 0xffffffff, e, f, g)
        state = tuple((old + new) & 0xffffffff for old, new in zip(state, (a, b, c, d, e, f, g, h)))
    return struct.pack(">8I", *state).hex()


def _check_sheet_chunk_types(data: bytes) -> None:
    if not isinstance(data, bytes) or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return  # validate_safe_image reports invalid input and incomplete chunks.
    offset = 8
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        if kind not in (b"IHDR", b"IDAT", b"IEND"):
            raise VisionError("UNSAFE_IMAGE_INPUT", "Stage 3 sheet PNG must not contain ancillary metadata chunks.")
        if kind == b"IHDR" and offset != 8:
            raise VisionError("UNSAFE_IMAGE_INPUT", "Duplicate PNG header.")
        offset += length + 12


def _validate_clean_sheet_png(data: bytes, *, sheet_id: str = "") -> None:
    try:
        validate_safe_image(SafeImage(sheet_id, data, "0" * 64))
    finally:
        # Apply the sheet-specific error even for metadata rejected by the general guard.
        _check_sheet_chunk_types(data)


def _validated_image(sheet: TileSheetBundle) -> SafeImage:
    data = sheet.sheet_png_bytes
    _validate_clean_sheet_png(data, sheet_id=sheet.sheet_id)
    seen = set()
    for slot, _ in sheet.slot_to_chunk_id:
        if type(slot) is not str or not re.fullmatch(r"R([1-9]|1[0-8])C([1-9]|1[0-8])", slot):
            raise VisionError("INVALID_SLOT_LABEL", "Expected a slot in R1C1..R18C18.")
        if slot in seen:
            raise VisionError("INVALID_SLOT_LABEL", "Duplicate slot label within a sheet.")
        seen.add(slot)
    veto = sheet.blur_veto_slots
    if (not isinstance(veto, Sequence) or isinstance(veto, (str, bytes, bytearray))
            or any(type(slot) is not str or slot not in seen for slot in veto)):
        raise VisionError("INVALID_SLOT_LABEL", "Blur veto slots must be a sequence of active slot labels.")
    return SafeImage(sheet.sheet_id, data, _sheet_sha256(data))


def _local_verdicts(sheet):
    active = {}
    verdicts = {}
    for slot, chunk in sheet.slot_to_chunk_id:
        if slot in sheet.blur_veto_slots:
            verdicts[chunk] = GateVerdict(chunk, "FAIL", "blur_smear", "fail_blur_smear")
        else:
            active[slot] = chunk
    return active, verdicts


def _invalidate_duplicate_chunks(sheets: Sequence[TileSheetBundle], results: dict[str, GateVerdict]) -> None:
    counts: dict[str, int] = {}
    for sheet in sheets:
        for _, chunk in sheet.slot_to_chunk_id:
            counts[chunk] = counts.get(chunk, 0) + 1
    for chunk, count in counts.items():
        if count >= 2:
            results[chunk] = _unverified(chunk)


class AdapterStage3QualityGate:
    def __init__(self, transport: Stage3TransportFn, *, config: Stage3Config | None = None,
                 policy: HarnessPolicy | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.transport = transport
        self.config = config or SOL_MEDIUM_STAGE3_CONFIG
        self.policy = policy or HarnessPolicy()
        self._sleep = sleep_fn

    def _evaluate(self, sheet: TileSheetBundle, image: SafeImage) -> dict[str, GateVerdict]:
        active, verdicts = _local_verdicts(sheet)
        if not active:
            return verdicts

        def send(hint: str) -> dict[str, object]:
            request = _request(self.config, image.clean_png_bytes, active_slots=tuple(active), hint=hint)
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(self.transport, request)
                return future.result(timeout=self.policy.timeout_sec)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        try:
            call = _ReadCall(image, self.policy, self._sleep)
            verdicts.update(call.read(send, lambda response: _sheet_verdicts(active, response)))
        except Exception:
            verdicts.update((chunk, _unverified(chunk)) for chunk in active.values())
        return verdicts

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
        _invalidate_duplicate_chunks(sheets, results)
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
            active, local = _local_verdicts(sheet)
            results.update(local)
            if (active or not local) and sheet.sheet_id in self.errors_by_sheet:
                raise self.errors_by_sheet[sheet.sheet_id]
            for chunk in active.values():
                results[chunk] = self.verdicts_by_chunk.get(chunk, GateVerdict(chunk, "PASS", "none", "pass"))
        _invalidate_duplicate_chunks(sheets, results)
        return results
