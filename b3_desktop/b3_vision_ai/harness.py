"""Execution policy, per-image diagnostics, and offline screen evaluation."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from b3_cropper.contracts import ConvertMode, ModelSpec, PhotoValue, SafeImage, ValueStatus

if TYPE_CHECKING:
    from .client import VisionAIClient


@dataclass(frozen=True)
class HarnessPolicy:
    max_workers: int = 1
    max_retries: int = 2
    timeout_sec: float = 10.0
    backoff_sec: float = 0.0
    retry_on_schema_error: bool = True

    def __post_init__(self) -> None:
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer.")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if not math.isfinite(self.timeout_sec) or self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be finite and positive.")
        if not math.isfinite(self.backoff_sec) or self.backoff_sec < 0:
            raise ValueError("backoff_sec must be finite and non-negative.")


PRODUCTION_HARNESS_POLICY = HarnessPolicy(max_workers=4, max_retries=2, timeout_sec=10.0, backoff_sec=0.2)


@dataclass(frozen=True)
class VisionTrace:
    operation: str
    image_tag: str
    spec_mode: str
    model_code: str
    attempts: int
    elapsed_ms: float
    matched_screen_type: str
    status: ValueStatus
    reason: str


@dataclass(frozen=True)
class ScreenEvalCase:
    case_id: str
    image: SafeImage
    spec: ModelSpec
    expected_raw: str | None
    expected_convert: ConvertMode = "number"
    expected_screen_type: str = ""


@dataclass(frozen=True)
class EvalCaseResult:
    case_id: str
    prediction: PhotoValue
    matched_value: bool
    false_auto: bool
    latency_ms: float


@dataclass(frozen=True)
class EvalSummary:
    total: int
    exact_matches: int
    exact_match_rate: float
    false_auto_count: int
    false_auto_rate: float
    safe_defer_count: int
    mean_latency_ms: float
    results: tuple[EvalCaseResult, ...]


def _matches(case: ScreenEvalCase, pred: PhotoValue) -> bool:
    if case.expected_raw is None:
        return pred.status != "auto"
    if pred.convert != case.expected_convert:
        return False
    if case.expected_screen_type and pred.matched_screen_type != case.expected_screen_type:
        return False
    if pred.raw_value == case.expected_raw:
        return True
    try:
        actual, expected = float(pred.raw_value), float(case.expected_raw)
    except ValueError:
        return False
    return math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= 1e-9


def evaluate_screen_harness(client: "VisionAIClient", cases: Sequence[ScreenEvalCase]) -> EvalSummary:
    results: list[EvalCaseResult] = []
    safe_defers = 0
    for case in cases:
        start = time.perf_counter()
        pred, = client.read_screens((case.image,), case.spec)
        latency = (time.perf_counter() - start) * 1000
        matched = _matches(case, pred)
        false_auto = pred.status == "auto" and not matched
        results.append(EvalCaseResult(case.case_id, pred, matched, false_auto, latency))
        if case.expected_raw is None and matched:
            safe_defers += 1

    total = len(results)
    matches = sum(r.matched_value for r in results)
    false_autos = sum(r.false_auto for r in results)
    return EvalSummary(
        total=total,
        exact_matches=matches,
        exact_match_rate=matches / total if total else 0.0,
        false_auto_count=false_autos,
        false_auto_rate=false_autos / total if total else 0.0,
        safe_defer_count=safe_defers,
        mean_latency_ms=sum(r.latency_ms for r in results) / total if total else 0.0,
        results=tuple(results),
    )
