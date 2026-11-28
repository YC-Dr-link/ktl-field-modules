"""먼지 측정기(BAM 1020 · MEZUS 610) 화면 판독.

1) 사진이 너무 작으면(긴 변 512px 미만) 바로 빈칸.
2) 사진 전체를 한 번 OCR → 화면 종류를 글자로 판별 (CALIBRATION MODE · CALIBRATE SETUP · Data Recall · MEZUS 기준점 시험 …).
   종류를 모르면 빈칸, 측정 중 화면이면 빈칸 + PRE_MEASURE_SCREEN.
3) 그 화면의 칸 이름(라벨: CAL MASS · ABS · Conc) 옆(오른쪽 · 아래) 숫자만 고른다. '가장 큰 숫자'는 쓰지 않는다.
   라벨 오른쪽 줄만 잘라 글자 인식을 한 번 더 해서(장당 0.1초) 옆 숫자와 대조한다 — LCD 점 글자가 자주 깨지므로.
4) 형식 · 범위 검사. 카운트(6자리 정수) · 메뉴 번호(끝이 점) · 0.000은 신뢰도 0.5 이하 + 경고.
   검사를 통과한 값끼리 다르면 0.5 이하 + 경고.
5) 사진 전체에서 라벨 옆 값을 못 찾았고 시간이 남으면 화면을 잘라 한 번 더 읽는다 (1장 10초 안).

빈칸 = values가 빈 ReadResult (서버가 needs_check로 채운다, API명세 §3.2).
화면 종류 목록은 _SCREENS 데이터만 고치면 된다 (devices.PROFILES와 같은 방식).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from ktl_contract import ReadError, ReadResult, Value, Warning

MIN_LONG_SIDE = 512        # 긴 변이 이보다 작으면 판독하지 않는다 (라돈 기기 확인용 작은 사진 등)
CROP_WIDTH = 800           # 화면 자르기 폭
ROW_WIDTH = 9              # 라벨 오른쪽 줄 다시 읽기 폭 (라벨 높이의 배수, 견본: "0.883 mg/cm2"가 다 들어옴)
ROW_TRIMS = ((0.0, 0.0), (0.2, 0.0), (0.0, 0.2))   # 줄 띠 위 · 아래를 라벨 높이의 이 비율만큼 깎아 본다 (윗줄 섞임 대비)
CROP_BUDGET_S = 6.0       # 여기까지 쓴 시간이 이보다 길면 자르기 OCR을 하지 않는다 (서버 10초 제한)
LOW = 0.5                  # 검사 실패 시 신뢰도 상한

_ITEM_LABELS = {
    "span_film": "스팬필름", "span_1": "스팬 1", "span_2": "스팬 2", "mid_film": "중간필름",
    "linearity": "직선성", "meas_flow": "측정유량", "rep_1": "반복성 1", "rep_2": "반복성 2",
    "rep_3": "반복성 3", "blank_1": "공시험 1", "blank_2": "공시험 2", "blank_3": "공시험 3",
    "env": "온도 · 압력 · 습도",
}


@dataclass(frozen=True)
class _Screen:
    id: str
    title: str                         # 경고 문장에 쓰는 화면 이름
    match: tuple[str, ...]             # 이 글자(소문자 · 띄어쓰기 없음) 중 하나가 있으면 이 화면. "a+b" = a와 b가 다 있으면
    kind: str = "value"                # value: 라벨 옆 값 하나 · measuring: 측정 중 · multi: 값 목록(2차)
    labels: tuple[str, ...] = ()       # 값 칸 이름 정규식 (글자 앞부분이 맞으면 라벨. OCR이 CAL→CAC·CHL로 읽기도 함)
    label: str = ""                    # Value에 붙일 칸 표시 이름
    unit: str | None = None
    pattern: str = r"^[+-]?\d+\.\d+$"  # 값 형식
    value_range: tuple[float, float] | None = None
    items: frozenset[str] = field(default_factory=frozenset)   # 이 화면에서 읽는 촬영 항목 (비면 검사 안 함)
    sides: tuple[str, ...] = ("right", "below")                # 라벨 기준 값을 찾는 방향
    reread_row: bool = True            # 라벨 오른쪽 줄만 잘라 한 번 더 읽는다 (LCD 점 글자를 전체 OCR이 자주 깨뜨림)


# 순서대로 대조한다 (먼저 맞는 것). 화면 종류 · 라벨 · 항목 연결은 이슈 #6(통합 검증 V2 §8)에 적힌 것.
# 'Data Recall'은 BAM 몸체 버튼 글자라 모든 BAM 사진에 보이므로 화면 판별에 쓰지 않는다 (화면 안 SELECT DAY로 판별).
# TODO(확인 필요): 값 범위는 이슈의 예시값(CAL MASS 0.8xx · ABS 0.865 · Conc -0.00x)과 견본(CAL MASS 0.524)만 보고 넓게 잡았다.
# TODO(확인 필요): 중간필름 · 직선성 · 온도/압력/습도 화면의 종류와 라벨을 모른다 → 지금은 '모르는 화면'이라 빈칸.
#                  측정유량은 견본상 Alicat 유량계 화면 → flowmeter Reader 쪽과 연결할지 확인.
_SCREENS: tuple[_Screen, ...] = (
    _Screen("bam_calibration", "CALIBRATION MODE", ("calibrationmode", "refmbrn"), labels=(r"(?:c?\w{1,2})?mass",),
            label="CAL MASS", unit="mg/cm²", pattern=r"^\d\.\d{3}$", value_range=(0.3, 1.5),
            items=frozenset({"span_1", "span_2", "rep_1", "rep_2", "rep_3"})),
    _Screen("bam_setup", "CALIBRATE SETUP", ("calibratesetup", "spancheck", "abs:"), labels=(r"abs",), label="ABS",
            unit="mg/cm²", pattern=r"^\d\.\d{3}$", value_range=(0.3, 1.5), items=frozenset({"span_film"})),
    _Screen("bam_recall", "Data Recall", ("selectday",), labels=(r"c[o0][n0][c0]",), label="Conc",
            unit="mg/m³", pattern=r"^[+-]?\d\.\d{3}$", value_range=(-0.1, 0.1),
            items=frozenset({"blank_1", "blank_2", "blank_3"})),
    # MEZUS (견본 3장 기준): OCR이 한글 화면 글자(기준점 시험 · 필름밀도 · 표보기)를 못 읽으므로 영문 · 숫자로 판별한다.
    #   표보기: 시간 머리글 00h 01h 02h … (상태줄은 Running이어도 측정 중 화면이 아님)
    #   기준점 시험 진행 중: 상태줄 'Span Test' · 진행 표시 '>>>' (5회 목록이 0.000으로 참) → 빈칸 + 경고
    #   기준점 시험 끝: 'PM Analyzer'(화면 오른쪽 메뉴 제목) + 'mg/cm2' 줄 → 그 줄 오른쪽 값(필름밀도)
    # TODO(확인 필요): 필름밀도 5회 목록 중 기록부에 무엇을 쓰는지(화면 대표값 · 평균 · 각 회) 담당자 확인. 지금은 화면 대표값 하나.
    _Screen("mezus_table", "MEZUS 표보기", ("표보기", "tableview", "00h+01h+02h"), kind="multi"),
    _Screen("mezus_span_running", "MEZUS 기준점 시험(진행 중)", ("spantest", ">>>"), kind="measuring"),
    _Screen("mezus_span", "MEZUS 기준점 시험", ("기준점시험", "pmanalyzer+mg/cm2", "mezus+mg/cm2"),
            labels=(r"m[g9]/c?m?[2²]",), label="필름밀도", unit="mg/cm²", pattern=r"^\d\.\d{3}$",
            value_range=(0.3, 1.5), sides=("right",), reread_row=False),
    # TODO(확인 필요): 'Running'만 보이는 다른 MEZUS 화면(상태 등)은 견본에 없다. 지금은 측정 중으로 보고 빈칸.
    _Screen("mezus_measuring", "MEZUS 측정 중", ("running", "측정중"), kind="measuring"),
)

_NUMBER = re.compile(r"[+-]?(?:\d+\.\d+|\d+\.?|\.\d+)")


@dataclass(frozen=True)
class _Box:
    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass
class _Pick:
    value: str
    confidence: float
    box: _Box
    warnings: list[Warning] = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _number_in(text: str) -> str | None:
    """글자에서 숫자 하나 (단위 · 기호가 붙어 있어도). 숫자가 없으면 None."""
    match = _NUMBER.search(re.sub(r"\s+", "", text))
    return match.group(0) if match else None


def _is_value_box(box: _Box) -> bool:
    """숫자로 시작하거나("0.883 mg/cm2") 숫자가 글자의 절반 이상인 상자만 값 후보 ("mg/cm2" · "MEZUS 610"은 제외)."""
    text = re.sub(r"\s+", "", box.text)
    number = _number_in(text)
    return number is not None and (text.startswith(number) or len(number) * 2 >= len(text))


def _classify(boxes: list[_Box]) -> _Screen | None:
    joined = "".join(_norm(b.text) for b in boxes)
    return next((s for s in _SCREENS if any(all(p in joined for p in m.split("+")) for m in s.match)), None)


def _label_remainder(box: _Box, screen: _Screen) -> str | None:
    """라벨 글자면 라벨 뒤에 남은 글자 (없으면 ""). 라벨이 아니면 None."""
    text = _norm(box.text)
    for label in screen.labels:
        if match := re.match(label, text):
            return text[match.end():]
    return None


def _neighbour(label: _Box, numbers: list[_Box], sides: tuple[str, ...]) -> _Box | None:
    """라벨 옆(같은 줄 오른쪽 · 왼쪽, 바로 아래)에서 가장 가까운 숫자 상자."""
    best: tuple[float, _Box] | None = None
    h = label.h
    for box in numbers:
        if box is label:
            continue
        same_row = abs(box.cy - label.cy) <= 0.6 * max(h, box.h)
        distances = []
        if "right" in sides and same_row and box.x1 >= label.x2 - 0.3 * h:
            distances.append(box.x1 - label.x2)
        if "left" in sides and same_row and box.x2 <= label.x1 + 0.3 * h:
            distances.append(label.x1 - box.x2)
        overlaps = box.x1 <= label.x2 + 2 * h and box.x2 >= label.x1 - 2 * h
        if "below" in sides and overlaps and 0 <= box.y1 - label.y2 + 0.2 * h <= 4 * h:
            distances.append(box.y1 - label.y2)
        if distances and (best is None or min(distances) < best[0]):
            best = (min(distances), box)
    return best[1] if best else None


def _check(value: str, confidence: float, screen: _Screen) -> tuple[float, list[Warning]]:
    """형식 · 범위 검사. 실패하면 신뢰도 0.5 이하 + 경고."""
    warnings: list[Warning] = []
    digits = value.lstrip("+-")
    # TODO(확인 필요): 공시험 Conc는 실제로 0.000일 수도 있다. 지금은 이슈 #6대로 0.000이면 확인 필요로 둔다.
    if re.fullmatch(r"0?\.0+|0", digits):
        warnings.append(Warning("PRE_MEASURE_SCREEN", "측정 전 화면(0.000)일 수 있습니다."))
    elif value.endswith("."):
        warnings.append(Warning("FORMAT_CHECK_FAILED", f"{screen.label} 값이 메뉴 번호({value})로 보입니다. 값을 확인해 주세요."))
    elif re.fullmatch(r"\d{5,}", digits):
        warnings.append(Warning("FORMAT_CHECK_FAILED", f"{screen.label} 값이 카운트({value})로 보입니다. 값을 확인해 주세요."))
    elif not re.fullmatch(screen.pattern, value):
        warnings.append(Warning("FORMAT_CHECK_FAILED", f"{screen.label} 값({value})의 형식이 예상과 다릅니다. 값을 확인해 주세요."))
    elif screen.value_range and not screen.value_range[0] <= float(value) <= screen.value_range[1]:
        warnings.append(Warning("FORMAT_CHECK_FAILED", f"{screen.label} 값({value})이 예상 범위 밖입니다. 값을 확인해 주세요."))
    return (min(LOW, confidence) if warnings else confidence), warnings


def _agree(reads: list[tuple[str, float, _Box]], screen: _Screen) -> _Pick:
    """같은 칸을 두 방법(옆 상자 · 줄 다시 읽기)으로 읽은 값 맞추기. 검사를 통과한 값끼리 다르면 0.5 이하."""
    checked = []
    for value, score, box in reads:
        confidence, warnings = _check(value, score, screen)
        checked.append(_Pick(value, confidence, box, warnings))
    valid = [p for p in checked if not p.warnings]
    if not valid:
        return max(checked, key=lambda p: p.confidence)
    best = max(valid, key=lambda p: p.confidence)
    if len({p.value for p in valid}) > 1:
        best.confidence = min(LOW, best.confidence)
        best.warnings.append(Warning("OCR_VARIANTS_DISAGREE", f"{screen.label} 값을 두 번 읽은 결과가 다릅니다. 값을 확인해 주세요."))
    return best


def _pick(boxes: list[_Box], screen: _Screen, reread=None) -> _Pick | None:
    """화면의 라벨 옆 값. 라벨을 못 찾거나 옆에 숫자가 없으면 None.

    reread(label_box) → [(글자, 점수, 상자), …]: 라벨 오른쪽 줄을 따로 읽는 함수 (없으면 옆 상자만 쓴다).
    """
    numbers = [b for b in boxes if _is_value_box(b)]
    found: list[_Pick] = []
    for box in boxes:
        rest = _label_remainder(box, screen)
        if rest is None:
            continue
        reads: list[tuple[str, float, _Box]] = []
        if rest and (inline := _number_in(rest)) is not None:
            reads.append((inline, box.score, box))
        else:
            if (near := _neighbour(box, numbers, screen.sides)) is not None:
                reads.append((_number_in(near.text), min(box.score, near.score), near))
        for text, score, row_box in (reread(box) if reread is not None and screen.reread_row else []):
            label_rest = _label_remainder(_Box(text, score, 0, 0, 0, 0), screen)
            if label_rest is not None:       # 라벨부터 읽은 줄: 라벨 뒤 첫 숫자
                if (number := _number_in(label_rest)) is not None:
                    reads.append((number, score, row_box))
            elif match := re.match(r"\s*[:;]?\s*([+-]?\d+(?:\.\d+)?\.?)", text):   # 값만 읽은 띠: 맨 앞 숫자
                reads.append((match.group(1), score, row_box))
        if reads:
            found.append(_agree(reads, screen))
    if not found:
        return None

    pick = max(found, key=lambda p: p.confidence)
    if len({p.value for p in found}) > 1:
        pick.confidence = min(LOW, pick.confidence)
        pick.warnings.append(Warning("MULTIPLE_CANDIDATES", f"{screen.label} 칸 값 후보가 여러 개입니다. 값을 확인해 주세요."))
    pick.confidence = max(0.0, min(1.0, pick.confidence))
    return pick


def _ocr_boxes(image) -> list[_Box]:
    """rapidocr 결과 → 축 정렬 상자 목록. OCR 엔진이 없으면 ReadError."""
    from . import screen as screen_module

    result = screen_module._ocr(image)
    if result is None:
        raise ReadError("OCR 엔진을 사용할 수 없습니다. readers[screen] 설치가 필요합니다.")
    texts = result.txts if result.txts is not None else []
    scores = result.scores if result.scores is not None else []
    boxes = result.boxes if result.boxes is not None else []
    out = []
    for text, score, box in zip(texts, scores, boxes):
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        out.append(_Box(str(text), max(0.0, min(1.0, float(score))), min(xs), min(ys), max(xs), max(ys)))
    return out


def _row_reader(image):
    """라벨 오른쪽 줄(라벨 높이 그대로, 폭 = 라벨 높이 × ROW_WIDTH)만 글자 인식. 장당 0.1초 안쪽.

    글자 찾기(det) 없이 인식(rec)만 돌린다. 줄 높이를 라벨에 딱 맞춰야 윗줄 카운트가 섞이지 않는다.
    """
    from . import screen as screen_module

    height, width = image.shape[:2]

    def reread(label: _Box) -> list[tuple[str, float, _Box]]:
        """라벨 오른쪽 띠(값만) 3가지 + 라벨부터 값까지 한 줄(라벨이 값과 붙어 깨진 경우) 1가지."""
        engine = screen_module._engine
        right = int(min(width, label.x2 + ROW_WIDTH * label.h))
        if engine is None or right - label.x2 < 2 * label.h:
            return []
        strips = [(int(label.x2), top, bottom) for top, bottom in ROW_TRIMS] + [(int(max(0, label.x1)), 0.0, 0.0)]
        reads = []
        saved = (engine.use_det, engine.use_cls, engine.use_rec)
        try:   # rapidocr는 호출 인자를 기억하므로 끝나면 원래대로 돌린다 (screen.py의 다음 OCR이 깨지지 않게)
            for x1, top, bottom in strips:
                x2 = right
                y1 = int(max(0, label.y1 + top * label.h))
                y2 = int(min(height, label.y2 + 1 - bottom * label.h))
                if y2 - y1 < 4:
                    continue
                result = engine(image[y1:y2, x1:x2], use_det=False, use_cls=False, use_rec=True)
                if result.txts:
                    score = max(0.0, min(1.0, float(result.scores[0])))
                    reads.append((result.txts[0], score, _Box(result.txts[0], score, x1, y1, x2, y2)))
        finally:
            engine.use_det, engine.use_cls, engine.use_rec = saved
        return reads

    return reread


def _read_crop(image, boxes: list[_Box], screen: _Screen) -> tuple[_Pick, list[int]] | None:
    """화면을 잘라(고른 쪽 하나만) 다시 읽는다. 화면을 못 찾으면 None. 돌려주는 bbox는 받은 사진 좌표."""
    import numpy as np

    from . import screen as screen_module

    texts = [(b.text, np.array([[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]], np.float32)) for b in boxes]
    try:
        crops = screen_module._crops(image, texts, None, CROP_WIDTH)
    except ReadError:
        return None
    crop, source_to_crop, _ = crops[0]
    pick = _pick(_ocr_boxes(crop), screen, _row_reader(crop))
    if pick is None:
        return None
    return pick, _to_source(pick.box, np.linalg.inv(source_to_crop), image.shape)


def _to_source(box: _Box, crop_to_source, shape) -> list[int]:
    import cv2
    import numpy as np

    points = np.array([[[box.x1, box.y1], [box.x2, box.y1], [box.x2, box.y2], [box.x1, box.y2]]], np.float32)
    mapped = cv2.perspectiveTransform(points, crop_to_source)[0]
    height, width = shape[:2]
    x1 = max(0, min(width - 1, int(np.floor(mapped[:, 0].min()))))
    y1 = max(0, min(height - 1, int(np.floor(mapped[:, 1].min()))))
    x2 = max(x1, min(width - 1, int(np.ceil(mapped[:, 0].max()))))
    y2 = max(y1, min(height - 1, int(np.ceil(mapped[:, 1].max()))))
    return [x1, y1, x2, y2]


def _bbox(box: _Box, shape) -> list[int]:
    height, width = shape[:2]
    x1 = max(0, min(width - 1, int(box.x1)))
    y1 = max(0, min(height - 1, int(box.y1)))
    return [x1, y1, max(x1, min(width - 1, int(round(box.x2)))), max(y1, min(height - 1, int(round(box.y2))))]


def _blank(code: str, message: str) -> ReadResult:
    return ReadResult(values=[], warnings=[Warning(code, message)])


class DustReader:
    """화면 종류를 먼저 알아보고, 그 화면의 칸 이름 옆 값 하나만 읽는다. 모르면 빈칸."""

    name = "dust"

    def __init__(self) -> None:
        try:
            import numpy as np

            from . import screen
        except ImportError:
            return
        if screen._engine is None:
            screen._ocr(np.zeros((48, 48, 3), dtype=np.uint8))

    def read(self, image_path: str, item: str) -> ReadResult:
        try:
            from .preprocess import load_image
        except ImportError as error:
            raise ReadError("먼지 화면 판독 기능을 사용할 수 없습니다. readers[screen] 설치가 필요합니다.") from error

        start = time.monotonic()
        image = load_image(image_path)
        if max(image.shape[:2]) < MIN_LONG_SIDE:
            return _blank("IMAGE_TOO_SMALL", "사진이 너무 작아 판독하지 않았습니다. 화면을 가까이 다시 찍어 주세요.")

        boxes = _ocr_boxes(image)
        screen = _classify(boxes)
        if screen is None:
            return _blank("UNKNOWN_SCREEN", "먼지 측정기 화면 종류를 알아보지 못했습니다. 값을 직접 확인해 주세요.")
        if screen.kind == "measuring":
            return _blank("PRE_MEASURE_SCREEN", "측정 중 화면입니다. 측정이 끝난 결과 화면을 찍어 주세요.")
        if screen.kind == "multi":
            # TODO(확인 필요): 한 화면의 값 목록(MEZUS 5회 · 공시험 표)은 2차 (ktl-field-server#46). 지금은 빈칸.
            return _blank("MULTI_VALUE_SCREEN", f"{screen.title} 화면의 여러 값은 아직 자동으로 읽지 않습니다. 직접 입력해 주세요.")

        pick = _pick(boxes, screen, _row_reader(image))
        bbox = _bbox(pick.box, image.shape) if pick else None
        if pick is None and time.monotonic() - start < CROP_BUDGET_S:
            # 사진 전체에서 라벨 · 값을 못 찾았을 때만 화면을 잘라(고른 쪽 하나) 한 번 더 읽는다
            cropped = _read_crop(image, boxes, screen)
            if cropped is not None:
                pick, bbox = cropped
        if pick is None:
            return _blank("LABEL_NOT_FOUND", f"{screen.title} 화면에서 {screen.label} 값을 찾지 못했습니다. 값을 직접 확인해 주세요.")

        warnings = list(pick.warnings)
        confidence = pick.confidence
        if screen.items and item in _ITEM_LABELS and item not in screen.items:
            confidence = min(LOW, confidence)
            warnings.append(Warning(
                "ITEM_SCREEN_MISMATCH",
                f"촬영 항목({_ITEM_LABELS[item]})과 화면({screen.title})이 맞지 않습니다. 사진을 확인해 주세요."))
        return ReadResult(
            values=[Value(key="value", label=_ITEM_LABELS.get(item, screen.label), value=pick.value,
                          unit=screen.unit, confidence=confidence, bbox=bbox)],
            warnings=warnings,
        )
