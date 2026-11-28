"""Measure dust-reader accuracy on the fictional synthetic dataset.

Usage: ``python -m ktl_readers.accuracy [folder]`` — the folder holds ``*.jpg`` + ``*.json`` answers in the
synthetic format (default: readers/synthetic/dust). Prints field accuracy, confident-wrong count and timing.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ktl_contract import ReadError

from . import get_reader

SYNTHETIC_ROOT = Path(__file__).resolve().parents[1] / "synthetic" / "dust"
MIN_FIELD_ACCURACY = 0.85
CONFIDENT = 0.8            # 이 이상이면 서버가 auto로 내보낸다 (API명세 §1)
TIME_LIMIT_S = 10.0


@dataclass
class Metrics:
    correct: int = 0
    total: int = 0
    confident_wrong: list[str] = field(default_factory=list)
    too_slow: list[str] = field(default_factory=list)
    by_model: dict[str, list[int]] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def evaluate(root: Path = SYNTHETIC_ROOT) -> Metrics:
    reader = get_reader("dust", fake_fallback=False)
    image_paths = sorted(root.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"먼지 평가 이미지가 없습니다: {root}")

    metrics = Metrics()
    for image_path in image_paths:
        answer = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))
        expected = answer["values"].get("value")
        start = time.monotonic()
        try:
            values = reader.read(str(image_path), answer["item"]).values
        except ReadError:
            values = []
        if time.monotonic() - start > TIME_LIMIT_S:
            metrics.too_slow.append(image_path.name)
        got = next((v for v in values if v.key == "value"), None)
        ok = got.value == expected if got is not None else expected is None
        if got is not None and got.value != expected and got.confidence >= CONFIDENT:
            metrics.confident_wrong.append(f"{image_path.name}: {got.value} ({got.confidence:.2f}), 정답 {expected}")
        counts = metrics.by_model.setdefault(answer["model"], [0, 0])
        counts[0] += ok
        counts[1] += 1
        metrics.correct += ok
        metrics.total += 1
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    metrics = evaluate(Path(args[0]) if args else SYNTHETIC_ROOT)
    print(f"dust: field accuracy {metrics.correct}/{metrics.total} ({metrics.accuracy:.1%})")
    for model, (correct, total) in sorted(metrics.by_model.items()):
        print(f"  {model}: {correct}/{total} ({correct / total:.1%})")
    print(f"confident wrong (>= {CONFIDENT}): {len(metrics.confident_wrong)}")
    for line in metrics.confident_wrong:
        print(f"  {line}")
    print(f"over {TIME_LIMIT_S:.0f}s: {len(metrics.too_slow)} {metrics.too_slow or ''}")
    if metrics.accuracy < MIN_FIELD_ACCURACY or metrics.confident_wrong or metrics.too_slow:
        print(f"FAIL: need >= {MIN_FIELD_ACCURACY:.0%}, no confident wrong value, no timeout.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
