# B-3 정도검사 기록부·사진 판독 백엔드

시료채취·먼지 자동측정기 정도검사 기록부(PDF)와 태블릿 측정 사진을 판독·대조해 CLAYDOX 반입용 CSV/TXT를 생성한다.

## 실행
```bash
pip install -e ".[test]"
pytest -q tests
```
오프라인 한글 OCR 모델 경로는 `B3_OCR_MODEL_PATH` 환경변수 또는 `b3_local_ocr/models/korean_PP-OCRv5_rec_mobile.onnx`로 지정한다.
