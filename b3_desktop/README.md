# B-3 정도검사 기록부·사진 판독 백엔드

시료채취·먼지 자동측정기 정도검사 기록부(PDF)와 태블릿 측정 사진을 판독·대조해 CLAYDOX 반입용 CSV/TXT를 생성한다.

## 실행
```bash
pip install -e ".[test]"
pytest -q tests
```
오프라인 한글 OCR 모델 경로는 `B3_OCR_MODEL_PATH` 환경변수 또는 `b3_local_ocr/models/korean_PP-OCRv5_rec_mobile.onnx`로 지정한다.

## LCD 묶음 판독과 검수

화면별 입력·반환 타입, 검수 상태, 이어하기 및 오류 처리는 [데스크톱 UI 인터페이스 계약](docs/ui-interface.md)을 참고한다.

1. 일련번호와 측정 사진 목록으로 `controller.open_lcd_session(serial_no, photo_paths)`를 호출한다. 기본 `review_mode="manual"`에서는 사람이 모든 필드를 확인한다. `"ai_assisted"`에서는 화질·형식 검사를 통과하고 주의 이력이 없는 필드를 자동 승인한다. `auto_run=False`는 판독 시작만 미룬다.
2. `session.photo_review_statuses()`는 촬영 순서대로 **모든 사진**의 `photo_index`(0부터), `status`, `field_keys`, `reason`을 반환한다. 상태는 `unread`, `reading`, `needs_template`, `failed`, `needs_review`, `ready`, `excluded`이다. UI는 상태별 표시와 이동을 담당한다.
3. `active_items()`에서 크롭과 판독값을 보여준 뒤 `approve_field()` 또는 `edit_field()`로 검수를 저장한다. 화면 템플릿이 없으면 `preview_lcd_panel()`로 이미지를 보여주고, `save_template_and_reread(template, photo_indices=[index])`로 해당 사진을 다시 읽는다. 측정 대상에서 사진 전체를 빼려면 `exclude_photo(index, reason)`으로 사유를 기록한다.
4. 검수 중 종료해도 `controller.list_lcd_drafts()`로 작성 중인 검사 목록을 받아 `controller.open_lcd_session(serial_no, [], session_uuid=uuid, auto_run=False)`로 다시 연다. 저장된 검수 모드와 크롭·AI 원값·사람 수정값을 복원한다. 미판독 사진은 해당 인덱스로 `run_pipeline(indices)`를 호출한다. 동일 검사를 두 창에서 수정해 `DRAFT_CONFLICT`가 발생하면 최신 초안을 다시 연다.
5. `session.finalize_exam(out_path=csv_path)`가 입력 사진별 필수 필드와 승인 상태를 대조한다. 미완료 사진은 `UNCONFIRMED_VALUES`와 사진별 사유로 돌아온다. DB 확정 후 파일 쓰기가 실패하면 동일 UUID로 기존 확정값을 재출력할 수 있다.

초안은 로컬 SQLite에 마스킹된 사진·필드 PNG·검수 상태를 보관한다. 판독 호출이 결과를 반영할 때와 승인·수정·제외가 성공할 때 저장된다. 최종 검사에는 필드 PNG, 환산 전 AI 원값과 최종값, 승인 출처, 사진 목록과 제외 사유가 남는다. 과거 DB의 승인 출처는 미상으로 보존한다. `list_exam_chunks_metadata()`의 `review_source`가 `human_approved` 또는 `human_edited`인 필드만 고르면 사람이 확인한 자료를 추출할 수 있다. `get_chunk_png()`로 이미지 바이트를 읽는다.

### 재판독과 이전 검수 이력

이미 검수한 사진의 재판독이 실패하면 사진 상태와 사유를 확인하고 해당 사진만 다시 읽는다. 저장된 크롭과 사람의 수정값은 초안을 다시 열어 확인할 수 있다. 템플릿의 표시명만 바뀌면 같은 근거 이미지의 검수값을 유지한다. 크롭 좌표나 변환 규칙이 달라진 필드는 새 결과를 직접 확인해야 한다.

현재 CSV에서 빠진 과거의 사람 검수 결과는 초안에서 `session.superseded_reviews()`로 조회한다. 확정 후에는 `controller.list_superseded_reviews(exam_log_id)`에서 이력 ID를 얻고 `controller.get_superseded_crop(history_id)`로 당시 크롭을 불러온다. 이 목록은 현재 CSV에 반영된 필드 목록과 구분해 표시한다.

템플릿 편집기를 열 때 `template_for_edit(key)`가 반환한 정의를 보관하고 저장 시 `expected_template`으로 전달한다. 다른 창이 먼저 좌표나 필드를 바꿨으면 `STALE_TEMPLATE`이 발생한다. 변경된 정의를 다시 열어 수정한다.
