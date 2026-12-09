# B-3 데스크톱 UI 인터페이스 계약

**대상**은 기록부와 LCD 측정 사진을 처리하는 독립 데스크톱 앱의 UI·통합 담당자다. 앱은 Python 3.11 이상에서 구성한 `ExamController`를 각 화면에 전달한다. LCD 검사 한 건은 **일련번호 하나와 작업자가 선택한 측정 사진 묶음 하나**에 대응한다.

## 1. 작업대에서 세션 열기

### 설정 화면에서 API 키 등록

`controller.save_api_key(provider, api_key) → None`을 저장 버튼에서 호출한다. 공급자 ID는
`"gemini"`와 `"openai"`다. 같은 공급자에 다시 저장하면 해당 키만 교체한다. Windows의 현재
사용자 자격 증명 저장소를 사용하므로 앱을 다시 열어도 유지된다. 성공한 뒤 화면의 입력란을 비우고
`controller.has_api_key(provider) → bool`로 등록 여부를 표시한다. 등록 상태는 API 인증 성공 여부와 별개다.

빈 키나 내부 공백에는 `INVALID_API_KEY`, 지원하지 않는 공급자에는 `INVALID_API_PROVIDER`가 발생한다.
저장소 접근 실패는 `CREDENTIAL_STORE_UNAVAILABLE` 또는 `CREDENTIAL_STORE_ERROR`로 처리한다.
부록의 전송 콜백은 요청을 보낼 때 `b3_controller.api_keys.read_api_key(provider)`로 등록된
문자열을 얻을 수 있다. 미등록이면 `None`이므로 해당 공급자의 키 입력을 안내한다.

### 측정 사진 묶음 시작

작업자가 스티커를 보고 측정 사진을 선택한 뒤 아래 순서로 호출한다. 예시의 `selected_paths`는 파일 경로 목록이다. 판독은 동기 호출이므로 긴 작업은 UI 이벤트 루프 밖에서 실행하고 결과를 화면에 전달한다.

```python
record, spec = controller.prepare_session(serial_no)
session = controller.open_lcd_session(
    serial_no, selected_paths, review_mode="manual", auto_run=False
)
inspection_id = session.session_uuid
session.run_pipeline()
photo_rows = session.photo_review_statuses()
fields = session.active_items()
```

| 호출 | 반환 및 사용 방법 |
|---|---|
| `controller.search_devices(query)` | `list[DeviceRecord]`. 일련번호 검색 후보를 표시한다. |
| `controller.prepare_session(serial_no)` | `(DeviceRecord 또는 None, ModelSpec)`. 등록된 기기는 `maker`, `model_code`, `approval_no`, `approval_date`, `last_exam_date`를 표시할 수 있다. 미등록 기기는 `record`가 `None`일 수 있다. |
| `controller.open_lcd_session(serial_no, photo_paths, *, mask_preset_path=None, session_uuid=None, auto_run=True, review_mode="manual")` | `LcdExamSession`. 새 검사의 UUID는 백엔드가 생성한다. `auto_run=True`는 새 묶음을 즉시 판독한다. 복구한 초안에는 저장된 모드와 상태가 적용된다. |
| `session.run_pipeline(photo_indices=None)` | `None`. 전체 또는 지정한 사진을 판독한다. 한 장만 재시도하려면 `session.run_pipeline([i])`를 호출한다. |
| `session.photo_review_statuses()` | 최초 사진 전체에 대한 상태 목록. 사진 목록과 미완료 사유를 표시한다. |
| `session.active_items()` | `list[ChunkReviewItem]`. 현재 템플릿에 연결된 필드를 사진 번호, 출력 순서, 필드 키 순으로 반환한다. |

`review_mode="manual"`에서는 정상 후보도 사람이 확인한다. `"ai_assisted"`에서는 백엔드가 자동 승인 조건을 통과한 필드를 승인한다. UI는 `auto_run`으로 판독 시작 시점만 정한다. 사진과 페이지 인덱스는 모두 0부터 시작한다. 사진 번호는 백엔드의 촬영시각 정렬 순서를 따르므로 카드에는 받은 `photo_index`를 보관한다.

## 2. 사진 목록과 필드 카드 그리기

`photo_review_statuses()`의 반환형은 `list[PhotoReviewStatus]`다. 각 원소는 아래 키를 가진 딕셔너리다. `reason`은 화면 표시용이고, 분기는 `status`로 한다. 필드가 생성되지 않은 사진도 이 목록에 포함된다.

```json
{"photo_index": 0, "status": "needs_review", "field_keys": ["flow"], "reason": "판독값을 확인해 주세요."}
```

| status | 화면 표시 | 다음 동작 |
|---|---|---|
| `unread` | 판독 전 | 해당 사진 판독 |
| `reading` | 판독 중 | 호출 완료 후 상태 재조회 |
| `needs_template` | 템플릿 필요 | 템플릿 등록·선택 후 해당 사진 재판독 |
| `failed` | 판독 실패 또는 재판독 필요 | 사유와 보관된 이전 검수값을 표시하고 재시도 |
| `needs_review` | 값 확인 필요 | `field_keys`와 `reason`을 표시하고 필드 확인 |
| `ready` | 사진 검수 완료 | 다음 사진으로 이동. 파일 생성 완료는 내보내기 성공 후 표시 |
| `excluded` | 사진 제외 | 작업자가 입력한 제외 사유 표시 |

필드 카드에는 `active_items()`에서 같은 `photo_index`의 항목을 찾아 **컬러 크롭 → 진단맵 → 편집 가능한 판독값** 순서로 배치한다.

| `ChunkReviewItem` 속성 | UI에서의 의미 |
|---|---|
| `photo_index`, `template_key`, `template_revision`, `field_key` | 어느 사진·화면·필드를 확인 중인지 식별 |
| `chunk_png_bytes`, `diag_png_bytes` | 88px 높이 컬러 크롭과 진단맵 PNG 바이트. 맵이 있을 때 동일 배율로 표시 |
| `ai_raw_value`, `final_value` | AI 최초 문자열과 현재 검수 문자열. 소수점·끝자리 0을 보존해 표시 |
| `gate_verdict` | 화질·형식 판정. `pass`도 직접 검수에서는 승인 전까지 미완료 |
| `status`, `review_action` | 필드 상태는 `auto / needs_check / resolved`. 결정은 `pending / force_approved / edited / auto_confirmed / excluded` |
| `priority_score` | 우선 검수 정렬에 쓰이는 점수. `session.review_items_by_priority()`는 점수 내림차순으로 보여주며 CSV 열 순서에는 영향을 주지 않는다. |

## 3. 승인·수정·제외

카드를 그릴 때 **그때의 세대와 템플릿 식별값**을 함께 보관한다. 클릭 시 이 값을 전달하면 사용자가 본 뒤 교체된 크롭에 승인이 붙는 일을 막을 수 있다. 아래에서 `edited_text`가 `None`이면 ‘맞음’, 문자열이면 ‘수정 후 다음’이다.

```python
i = item.photo_index
identity = dict(
    template_revision=item.template_revision,
    expected_template_key=item.template_key,
    expected_generation=session.photo_generation[i],
)

# 위 identity는 카드를 그릴 때 캡처하고, 아래 분기는 클릭 시 실행한다.
if edited_text is None:
    confirmed = session.approve_field(i, item.field_key, **identity)
else:
    confirmed = session.edit_field(i, item.field_key, edited_text, **identity)
```

두 호출 모두 갱신된 `ChunkReviewItem`을 반환한다. ‘다음’은 이미 읽은 결과 사이의 화면 이동이다. 한 사진에 필드가 여러 개면 각 호출의 성공을 확인한다. 두 번째 필드에서 실패해도 첫 번째로 성공한 결정은 저장되어 있다. 초안 저장 실패 시 해당 버튼을 성공 처리하지 말고 현재 상태를 다시 읽는다.

- `session.exclude_field(i, field_key, reason, **identity)`는 갱신된 항목을 반환한다. CSV 필수 필드를 개별 제외하면 해당 사진은 계속 미완료다.
- `session.exclude_photo(i, reason)`는 사진 전체를 제외하며 반환값은 `None`이다. 사유는 공백이 아닌 문자열이어야 한다.
- ‘숫자 전환 중’ 전용 결정값은 현재 계약에 없다. 작업자가 제외를 선택한 경우 사유를 입력받을 수 있다.

## 4. 화면 템플릿 등록·재판독

`controller.list_serial_templates(serial_no)`는 기기에 등록된 `list[TemplateSpec]`을 반환한다. 기존 템플릿을 적용할 때는 `session.assign_template_and_reread(i, template_key)`를 호출해 해당 사진의 검수 항목을 받는다.

`session.preview_lcd_panel(i, panel_mode="mono_lcd", canon_wh=(640, 320))`는 미리보기 PNG를 반환한다. 미등록 화면에서 LCD 좌표 자체가 없으면 마스킹된 전체 사진이 반환될 수 있다. 편집기에 저장하는 `rel_box`는 **바로 세운 패널 안**의 정규화 좌표 `(left, top, right, bottom)`이다. 전체 사진 좌표와 구분한다.

```python
from b3_cropper.contracts import TemplateFieldSpec, TemplateSpec

field = TemplateFieldSpec(
    field_key="flow", label="유량", rel_box=(0.15, 0.25, 0.80, 0.65),
    convert="number", export_csv=True, export_order=0,
)
template = TemplateSpec(template_key="flow_panel", fields=(field,))
saved = session.save_template_and_reread(template, photo_indices=[i])
```

예시 좌표는 실제 편집기의 선택값으로 교체한다. `convert`는 `"number"` 또는 `"x1000"`이다. 카드는 환산 전 값을 보여준다. 기존 양식 편집 시에는 `base = session.template_for_edit(key)`로 시작해 `session.save_template_and_reread(edited_template, photo_indices=[i], expected_template=base)`로 저장한다. `template_for_edit`의 반환형은 `TemplateSpec | None`, 저장의 반환형은 `TemplateSpec`이다. 삭제는 `session.delete_template(key) → bool`이다. `STALE_TEMPLATE`이면 최신 양식을 다시 열고, 성공 후에는 필드 카드와 식별값을 다시 읽는다.

## 5. 작성 중 검사 복구·폐기

```python
drafts = controller.list_lcd_drafts()  # 일련번호로 좁히려면 list_lcd_drafts(serial_no)
row = drafts[selected_row]
session = controller.open_lcd_session(
    row["serial_no"], [], session_uuid=row["session_uuid"], auto_run=False
)
photo_rows = session.photo_review_statuses()
```

초안 행의 키는 `serial_no`, `session_uuid`, `version`, `review_mode`, `updated_at`이다. UI는 선택한 행의 번호와 UUID로 다시 열고 남은 사진만 판독한다. `controller.update_serial(old_serial, new_serial)`로 기기 번호를 정정했다면 새 번호로 초안 목록을 다시 조회한다.

**‘창 닫기’와 ‘초안 폐기’는 다른 동작이다.** 창을 닫으면 성공적으로 저장된 검수 내용은 이어하기 목록에 남는다. 작업자가 영구 폐기를 선택하면 `controller.delete_lcd_draft(session_uuid) → bool`을 호출한다. 삭제했으면 `True`, 이미 없으면 `False`다. 삭제된 초안을 열어 둔 창은 더 사용하지 않는다.

## 6. 검사 확정과 파일 출력

```python
from b3_cropper.contracts import B3Error

try:
    saved_path = session.finalize_exam(out_path=path, fmt="csv", encoding="utf-8-sig")
except B3Error as exc:
    error_code, message = exc.code, exc.message
    photo_rows = session.photo_review_statuses()
```

- `session.can_finalize() → bool`은 버튼 표시용이다. 클릭 시 `finalize_exam()`이 측정 사진과 필수 필드를 다시 검증한다. 모든 사진을 제외한 경우에도 출력이 차단된다.
- 파일 하나는 `finalize_exam(out_path=..., fmt="csv" 또는 "txt") → Path`, 두 파일은 `finalize_exam(output_dir=...) → ExportResult`다. 결과 객체의 필드는 `exam_log_id`, `csv_path`, `txt_path`다. 디렉터리에는 `exam_<검사ID>.csv`와 `exam_<검사ID>.txt`가 생성된다. 위치 인자 `destination`, `out_path`, `output_dir` 중 정확히 하나만 지정한다.
- 선택 인자는 `exam_date`, `encoding`(`"utf-8-sig"` 또는 `"cp949"`), `prev_exam_override`다. 검사일은 `YYYY-MM-DD` 사용을 권장하며, 생략하면 묶음에서 추정한 검사일을 사용한다. 직전검사일 또는 접수번호를 직접 지정하려면 최초 확정 때 `prev_exam_override`에 문자열을 준다.
- CSV 한 행은 **첫 사진 촬영시각, 직전검사일 또는 지정값, 형식승인번호, 제조사, 일련번호, 확정 측정값들** 순이다. 백엔드가 촬영순과 필드 출력순을 적용하고 값을 환산한다.
- **파일 쓰기 실패 후 재시도:** `controller.list_lcd_exam_summaries(serial_no)`에서 `export_state="export_pending"`인 행을 고른다. 같은 일련번호·UUID에 `photo_paths=[]`, `auto_run=False`로 세션을 열고 쓰기 가능한 경로로 다시 내보낸다. 이 경로는 확정 당시 행을 사용한다. `exported`는 파일 쓰기까지 성공한 상태다.

## 7. 오류 처리

DB·업무 오류는 `B3Error.message`에서 읽고 `B3Error.code`로 분기한다. 검수 샘플 입력 단계에서 발생하는 `ValueError`는 잘못된 선택·변환·판독 근거로 처리한다. 아래는 화면에 복구 동작이 필요한 대표 코드다.

| 코드 | UI 동작 |
|---|---|
| `UNCONFIRMED_VALUES` | 사진별 상태·사유를 다시 받아 미완료 카드로 이동 |
| `INVALID_FIELD_VALUE`, `MISSING_EXCLUDE_REASON` | 입력을 유지하고 값 형식 또는 제외 사유를 수정 |
| `STALE_REVIEW_ITEM`, `STALE_REQUEST_TOKEN` | 오래된 결과를 버리고 카드·세대·현재 상태를 재조회 |
| `STALE_TEMPLATE`, `REASSIGN_FAILED` | 최신 양식 또는 대상 사진을 확인하고 지정·재판독 |
| `PHOTO_READ_IN_PROGRESS` | 진행 중 판독이 끝난 후 해당 카드 재조회 |
| `DRAFT_CONFLICT` | 다른 창의 변경·초안 폐기 등을 고려해 목록을 갱신하고 남아 있는 최신 초안을 다시 열기 |
| `DEVICE_SERIAL_CHANGED`, `SESSION_CONFLICT` | 일련번호·세션 UUID가 해당 검사와 일치하는지 확인 |
| `WRITE_FAILED`, `EXPORT_IO_ERROR`, `ENCODING_ERROR` | 경로·인코딩을 바로잡고, DB 확정 후 실패했으면 같은 UUID로 재출력 |
| `MISSING_LCD_COMPONENTS` | 앱 시작 코드에 LCD 판독기·검증기·렌더러 연결이 빠졌는지 확인 |

## 8. 확정 이력과 검수 이미지 조회

```python
logs = controller.list_lcd_exam_summaries(serial_no)
log_id = logs[selected_row]["exam_log_id"]
chunks = controller.list_exam_chunks_metadata(log_id)
png = controller.get_chunk_png(chunks[selected_field]["id"])
```

- `logs`는 딕셔너리 목록이다. 키는 `exam_log_id, session_uuid, serial_no, exam_date, photo_first, export_state, values`다.
- 필드 메타데이터에는 `id, photo_index, template_key, template_revision, field_key, gate_verdict, ai_raw_value, final_value, review_action, review_source, exclude_reason, rot_cw, lcd_box_ltrb_json, source_sha256`이 들어 있다. 이미지 자체는 `get_chunk_png(id) → bytes | None`로 별도 조회한다.
- 사람이 검증한 데이터셋에는 `review_source`가 `human_approved` 또는 `human_edited`인 필드를 사용한다. 나머지 출처는 `ai_auto`, `human_excluded`, 과거 출처 미상(`None`)이다. 수정 사례 조회는 `controller.list_human_corrections(serial_no)`다.
- 재판독으로 대체된 이전 검수는 작성 중에는 `session.superseded_reviews()`, 확정 후에는 `controller.list_superseded_reviews(log_id)`로 조회한다. 과거 크롭은 해당 목록의 ID로 `controller.get_superseded_crop(history_id) → bytes | None`를 호출한다. 기존 크롭 ID와 대체 이력 ID는 각 목록에서 따로 얻는다.

## 9. 기록부 PDF 화면과 일반 사진 내보내기

`controller.ingest_pdf(pdf_path, preset=None) → list[IngestPageResult]`는 페이지별 결과를 반환한다. `page_index`, `serial_no`, `record`, `warnings`, `field_statuses`, `field_crops`, `catalog_candidates`, `past_dates`를 사용한다.

| 페이지 상태 | UI 동작 |
|---|---|
| `skipped_existing` | 기존 기기 표시 |
| `registered_new` | 신규 등록 완료 표시 |
| `needs_check` | 경고와 필드별 PNG 표시. 일련번호 확인 후 `controller.ingest_page_with_serial(pdf_path, page_index, serial_no, preset=None)`로 한 페이지만 다시 읽기 |

사람이 최종 확인한 기기는 `controller.confirm_device(record, past_dates, selected_candidate=candidate) → DeviceRecord`로 저장한다. 대장 후보 선택이 필요 없으면 `selected_candidate`를 생략한다.

일반 사진 화면의 `controller.finalize_and_export(...)`, `controller.finalize_batch_and_export(...)`는 사진당 값 하나를 받는다. `PhotoValue`는 `photo_index` 기준으로 출력하며 누락·중복을 거부한다. 동일 검사 재시도에는 같은 `retry_key`와 같은 검사 내용을 전달한다. 다른 내용으로 키를 재사용하면 `RETRY_KEY_CONFLICT`다. **LCD 필드 크롭·사람 승인 출처가 필요한 화면의 저장 진입점은 `session.finalize_exam()`이다.**

## 부록. 앱 시작 시 컨트롤러 구성

아래 예시는 앱 통합 담당자가 한 번 수행한다. `db_path`는 노트북의 쓰기 가능한 DB 경로, `model_path`는 배포한 ONNX 모델 경로다. 앱 종료 시 `repo.close()`를 호출한다.

```python
from b3_controller import ExamController
from b3_cropper import doc_cropper, photo_masker, DefaultStage2CpuProcessor
from b3_device_db import SQLiteDeviceRepository
from b3_exporter import CsvTxtExporter
from b3_local_ocr import OnnxLocalOCREngine
from b3_vision_ai import AdapterVisionAI, AdapterStage1Extractor, AdapterStage3QualityGate

repo = SQLiteDeviceRepository(db_path)
controller = ExamController(
    cropper=doc_cropper, masker=photo_masker, ocr=OnnxLocalOCREngine(model_path),
    repo=repo, exporter=CsvTxtExporter(), vision=AdapterVisionAI(send_document),
    stage1=AdapterStage1Extractor(send_lcd), stage2=DefaultStage2CpuProcessor(),
    stage3=AdapterStage3QualityGate(send_quality),
)
```

실제 전송 함수는 앱이 주입한다. `send_document(prompt, png_bytes, json_schema)`는 파싱된 딕셔너리를 반환한다. `send_lcd(request)`, `send_quality(request)`는 각각 요청의 `config`, `prompt`, `json_schema`와 이미지 바이트(`png_bytes`, `sheet_png_bytes`)를 사용해 파싱된 딕셔너리를 반환한다.
## 기기 대장 · #33

UI는 기존 ExamController(아래 ctl) 인스턴스를 공유합니다.
`ctl.find_equipment("TAG-A")`는 정확히 일치하는 기기가 없으면 `None`, 빈 문자열이면
`MISSING_STICKER`를 반환하거나 발생시킵니다. `search_equipment(query)`와
`equipment_detail(equipment_id)`는 같은 모양의 행을 사용합니다.

    {"equipment_id": 1, "sticker": "TAG-A", "legacy_id": 3,
     "manufacturer_serial": "MFG-A", "model": "MODEL", "name": "meter",
     "recent_exam_date": null, "has_draft": 0}

장비만 먼저 만들 때는 `create_equipment("TAG-A", model="MODEL")`, 번호도 미확인이면
`create_equipment(None)`를 호출합니다. 기존 장비는 대장에 자동 노출되며 스티커는
확인 전까지 비어 있습니다. 사용자가 고른 행에 `ctl.set_equipment_sticker(id, "TAG-A", expected=None, expected_revision=rev)`로
연결합니다. 번호 정정은 기존 번호를 expected에 보냅니다. 중복은 STICKER_CONFLICT,
오래된 수정은 STALE_EQUIPMENT입니다. 두 번호가 같은 문자열이어도 자동 병합하지 않습니다.

스티커로 만든 장비와 B3 제조번호로 만든 장비가 둘 다 있으면 운영자가 두 행을 확인하고
`ctl.link_b3_equipment(스티커행ID, B3행ID, expected_sticker="TAG-A", expected_serial="MFG-A", expected_revision=rev, expected_b3_revision=b3_rev)`
를 호출합니다. 스티커 행이 대표 ID이며 이전 B3 대장 ID로도 대표 행을 열 수 있습니다.
확인 당시의 번호가 바뀌었거나 두 행에 서로 다른 스티커 또는 B3 장비가 있으면 처리를 중단합니다.
UI는 상세 조회의 identity_revision을 수정 요청의 expected_revision에 함께 보내야 합니다.
기존 장비의 기기정보 편집은 prepare_session/search_devices로 받은 DeviceRecord의 edit_equipment_id와
edit_revision 및 edit_origin을 유지한 채 confirm_device로 저장합니다. dataclasses.replace는 이 값을 보존합니다.
같은 장비에서 제조사 등 메타데이터가 바뀐 후 옛 조회본으로 날짜만 추가하면 최신 메타데이터를 보존합니다.
두 편집이 서로 다른 메타데이터 변경을 요청하면 STALE_EQUIPMENT입니다. 재시도·대기 내보내기의
동결 DeviceRecord는 edit_revision=0인 읽기 전용입니다. 편집 시 장비를 다시 조회합니다.
편집 도중 제조번호가 변경되거나 장비가 연결되면 STALE_EQUIPMENT를 반환합니다. 두 값이 없는
새 DeviceRecord는 새 기록부에서 직접 입력한 등록 자료로 처리합니다.
장비 대장의 제조번호와 기록부의 최초 확정 원문은 별도로 보존합니다. 기록부로 최초 확인한
모델명·기기명은 대장/B3에 해당 값이 비어 있을 때부터 장비 상세와 검색에 표시합니다.
첫 LCD 템플릿을 저장하면서 생성된 미등록 장비의 임시 모델명 `UNREGISTERED`는 확인한 기록부 모델명보다 후순위입니다.
이후 기록부의 값이 달라도 기존 대장 값이나 최초 확정된 표시값을 덮어쓰지 않습니다. 기록부에서 확인한
제조번호도 장비의 identity_revision을 올립니다. 기록부로만 등록한 장비도 같은 update_serial
호출로 현재 제조번호를 정정할 수 있으며 검색·상세·기록부 후보에 새 번호가 반영됩니다.
다른 제조번호로 승인된 두 대장의 연결은 최신 버전에서도 EQUIPMENT_SERIAL_CONFLICT입니다.
잘못 읽은 대장의 제조번호를 사람이 먼저 정정한 다음 연결합니다. 기존 복수 번호를 가진
대장은 record_serial_conflict가 참이므로 원본 쪽들을 확인한 뒤 그중 하나를 old로 지정합니다.
연결 시 상대 행의 expected_b3_revision도 전달합니다. A→B→A 뒤 늦게 도착한 요청은
STALE_EQUIPMENT이므로 최신 행을 다시 확인합니다. 컨트롤러의 스티커 정정·장비 연결 호출은 버전이 필수입니다. 직접 저장소를 호출하는 종전 버전 생략형은 문자열 비교만 수행합니다.


제조번호 정정은 `ctl.update_serial(old, new, equipment_id=id, expected_revision=rev)`입니다. 기기 ID와 제조번호의 같은 버전을 검증한 뒤 기존 초안도 갱신합니다. 종전 두 위치 인자는 호환 모드이며 제조번호 변경 시에도 identity_revision은 증가합니다.

## 선택형 기록부 가져오기 · #34

장비만 먼저 만들고 기록부는 나중에 연결할 수 있습니다. 기존 ingest_pdf 계약은 유지합니다.
새 가져오기 화면은 `controller.preview_record_files([path1, path2])`를 순회합니다.
PDF와 기존 cropper가 지원하는 래스터 이미지를 받습니다. 페이지 번호는 0부터 시작합니다.
실패는 source/page_index와 함께 반환하며 성공한 다른 페이지 결과는 계속 전달합니다.
not_record, needs_serial, needs_check, new_candidate, existing_candidate, already_imported를 구분합니다.
번호 보정은 `controller.preview_record_page(path, index, confirmed_serial="MFG-A", expected_sha=file_sha)`로 한 쪽만 다시 읽습니다.
미리보기 단계는 기존 장비를 수정하지 않습니다. 다음은 사용자가 날짜와 연결 대상을 확인한 뒤 호출합니다.

    page = controller.confirm_record_page(file_sha, page_index, proposal["record"],
                                    confirmed_dates, equipment_id=selected_equipment_id)

기등록 제조번호의 연결 대상을 생략하면 SELECT_EQUIPMENT입니다. 신규 장비만 equipment_id를 생략할 수 있습니다.
동일 파일 SHA-256 및 페이지의 재접수는 기존 ID를 반환합니다. 새 스캔의 확인 날짜는
이전 스캔과 구분해 보존합니다. `controller.equipment_record_pages(equipment_id)`는 등록된 쪽의 파일 해시,
페이지 인덱스, 검수된 필드·날짜를 반환합니다. 재시도 때는 같은 내용의 파일을 사용합니다.

같은 파일·쪽에 이전과 다른 확인 날짜나 필드를 제출하면 PAGE_REVISION_CONFLICT입니다.
이전 페이지를 조회해 차이를 보여주세요. 최초 승인값은 보존합니다. 검색에는 확인한 기록부의
제조번호도 포함됩니다. link_b3_equipment 확인 시 양쪽 장비의 기록부를 대표 장비로 함께 연결합니다.



## 검사 회차와 정정 · #35

visit_id는 앱이 한 회차를 시작할 때 생성하는 안정 ID입니다. 날짜·제조번호·시험 묶음을 키로 사용하지 않습니다.

    result = controller.save_inspection(equipment_id, visit_id, expected_version=0, request_key=request_id,
                                  state="draft", exam_date=None, photos=[photo_id],
                                  record_pages=[page_id], results={"values": ["1.23"]})
    previous = controller.previous_inspection(equipment_id, "2026-01-01", exclude_visit=visit_id)

확정 시 state="confirmed", 검사일, 직전 응답의 version과 새로운 request_key를 보냅니다.
오늘 날짜 선택과 직접 입력은 동일한 ISO 날짜 인자입니다. 정정은 같은 visit_id의 새 confirmed 버전입니다.
재시도는 같은 본문과 키를 유지합니다. 다른 내용 재사용은 REQUEST_CONFLICT, 오래된 버전은 STALE_INSPECTION입니다.
equipment_inspections(id)는 최신 회차 목록, inspection_version(visit_id, version)은 당시 장비·직전일 후보·
페이지 ID·사진 ID·결과 스냅샷입니다. 재출력에는 저장된 버전을 읽습니다. 기존 CSV 작성기는 그대로 사용합니다.
previous_inspection은 기준일 전의 최댓값과 그 날짜의 자료별 후보를 반환합니다. 기준일이 비면 선택 전 상태입니다.

`equipment_inspections(id)`는 미연결 B3 로그도 source="legacy_exam", b3_exam_log_id로 반환합니다.
연결한 로그는 해당 회차로 한 번만 표시됩니다. 후속 버전의 results에서 로그 ID를 생략하면 기존 연결을 보존합니다.
기록부·확정 회차가 연결된 장비의 B3 신규 검사는 동일한 날짜 출처에서 이번 검사일 전의 최근일을 선택합니다.
기존 출력 요청의 재시도는 원래 스냅샷을 사용합니다. 특정 정정 버전을 뽑으려면
`results={"photo_first":"first.png","values":["4"]}`에 실제 첫 사진명과 출력 순서의 변환값을 담아 확정하고
`controller.export_inspection_versions([(visit_id, version)], out_path)`를 호출하세요.
확정된 장비·직전일·값을 읽어 기존 CSV/TXT 작성기로 출력합니다. 필수 출력값이 없는 옛 버전은 MISSING_EXPORT_SNAPSHOT입니다.


승격 시 구 DB에 아직 남은 최초·최근일과 새 등록 시 확인 날짜를 별도로 보존합니다. 이미 소실된 중간 날짜는 추정하지 않습니다. 최초 연결 미리보기에서 exclude_b3_exam_log_id로 같은 B3 검사를 뺄 수 있습니다. 연결된 초안과 기존 확정 로그는 함께 표시하고, 새 버전을 확정한 뒤에만 중복 행을 숨깁니다. 연결한 B3 로그의 저장된 첫 사진·값·직전 대체값을 재출력에 사용합니다. 과거 회차에 제조사·승인번호의 스냅샷이 없는 경우 MISSING_EXPORT_SNAPSHOT입니다. 기존 저수준 review_mode=None 호출의 날짜 계약은 유지하며 화면의 신규 검사 확정은 기준일보다 앞선 이력만 사용합니다.

회차 CSV의 제조번호 열은 확인한 제조번호만 담습니다. 스티커만 확인했다면 빈칸입니다. B3 로그에 최초 연결·확정 시, 명시한 정정값이 없으면 미연결 초안보다 원본 출력 스냅샷의 첫 사진과 값이 우선합니다. 동결한 출력 둘째 열(대체값 또는 당시에 선택한 직전일)은 현재 계산한 직전 검사일과 별도이며 명시적 정정은 results.previous_override로 보냅니다. 낮은 수준의 record_exam 등록과 일반 사진 배치도 원본 출력 메타데이터를 보존합니다. 원래 메타데이터가 없는 구 로그는 연결·조회할 수 있지만, 당시 CSV를 재현할 근거가 없으면 MISSING_EXPORT_SNAPSHOT입니다. 장비의 최초·최근일은 정정된 출처 기준이고, 단순 기기 정보 수정은 그 날짜를 또 하나의 독립 검사로 등록하지 않습니다. 날짜를 별도로 확인한 경우 past_dates로 전달합니다.

기기정보 편집에서 조회로 표시된 최초·최근일은 과거 검사일로 추가하지 않습니다. 독립적인 새 기록부 원문으로 생성한 DeviceRecord의 최초·최근일은 기존 장비에도 반영됩니다. 조회본을 다른 신규 제조번호로 복사할 때는 조회 당시와 달라진 날짜만 추가합니다. 같은 날짜를 독립적으로 확인했다면 confirm_device의 past_dates로 명시합니다. UI는 controller의 equipment_inspections, inspection_version, previous_inspection, save_inspection, export_inspection_versions를 사용합니다.

같은 기록부를 사용하는 확정 회차의 날짜 정정은 CSV의 첫 사진명·제조사·승인번호·제조번호·수치와 둘째 열을 직전 확정 버전에서 승계합니다. snapshot.previous_exam은 새 날짜 기준으로 계산한 직전일 후보이며 새 버전의 CSV 둘째 열은 기존 출력값입니다. 해당 열도 정정하려면 확인한 값을 results.previous_override에 명시합니다. 다른 기록부를 새로 선택한 정정은 새 문서의 메타데이터를 사용합니다.
B3 로그를 연결해 확정한 회차도 이후 기록부를 교체하면 새 버전의 제조사·승인번호·제조번호를 새 문서에서 가져옵니다. 여러 쪽이면 목록의 마지막 확정 쪽을 사용합니다. 이후의 날짜 정정은 교체된 출력 열을 승계합니다.


## 검수 LCD 샘플 선택 수집 · #36

화면이 사용하는 공개 진입점은 `ExamController`입니다. 신규 앱은 장비 대장, 기록부 등록, 검사 저장·정정, CSV 및 샘플 ZIP 추출을 같은 컨트롤러에서 호출합니다. 기존 repo·하위 어댑터 호출도 호환됩니다. 아래 예시는 UI가 이미 검수한 한 칸을 보낼 때의 호출입니다.

```python
ctl.set_ocr_collection(True)  # 기본값 False, 설정 조회는 ctl.ocr_collection_enabled()
visit = dict(equipment_id=equipment_id, visit_id=visit_id, expected_version=0, request_key=request_id,
             state="confirmed", exam_date="2026-01-01", photos=[photo_id], record_pages=[],
             results={"photo_first": "first.png", "values": ["882"]})
decision = dict(photo=photo_id, screen="cal", field="mass", value_index=0, ocr_text="0.883",
                confirmed_text="0.882", review_source="human_edited", convert="x1000", position_reliable=True)
confirmed = ctl.save_reviewed_inspection(inspection=visit, samples=[decision])
rows = ctl.review_samples(visit_id, confirmed["version"])
if rows:
    preview = ctl.review_sample(rows[0]["id"])   # panel_png, field_png, metadata
    ctl.export_review_samples([rows[0]["id"]], selected_zip_path)
ctl.export_inspection_versions([(visit_id, confirmed["version"])], selected_csv_path)
```

- 앱 조립 시 `ExamController(..., tile_renderer=svd_tile, review_reader_version=build_id, review_capture=reader.capture)`로 설정합니다. reader.capture(photo, screen, field)는 판독기 저장소에서 해당 사진과 두 영역의 좌표를 찾아야 합니다. 일반 판독기는 b3_cropper.svd_tile.capture_source_rectangles(photo, original_bytes, screen, field, panel_box, field_box) 결과를 반환할 수 있습니다. source_size와 panel_box는 원본 사진 기준, field_box는 패널 기준이며 좌표는 반열린 정수 LTRB입니다. 불투명한 사진 ID 발급과 원본 연결은 실제 판독기 책임입니다. SHA-256 ID일 때는 실제 바이트의 해시까지 대조합니다. 0.1.3 앱의 판독기·화면 배선은 배포 앱에서 별도로 수행합니다.
- B3 세션이면 samples의 각 칸에 b3_chunk_id를, 최초 연결 results에 b3_exam_log_id를 추가하고 **같은 호출**에 session=ctl.open_lcd_session(...)에서 얻은 세션 객체를 전달합니다. 세션이 보유한 마스킹 사진·Stage 1 위치·템플릿으로 근거를 가져옵니다. UI는 PNG, 해시, 임의 검증 콜백을 조립할 필요가 없습니다. 원본 칸 PNG는 기존 B3 저장소를 참조합니다.
- value_index는 확정 버전의 results.values 순서입니다. OCR 원문·사람 확정문·number/x1000 변환 출력은 서로 구분합니다. 샘플의 변환값과 그 버전의 출력이 다르면 전체 요청을 거절합니다. 사람이 검수한 위치가 확실한 칸만 보냅니다. 자동 승인·위치 불명은 샘플에서 제외합니다.
- 최초 확정에서 수집을 껐어도 이후 정정은 가능합니다. B3의 첫 샘플 텍스트·출처가 저장된 원래 사람 결정과 일치하면 그 칸을 수집합니다. 처음 수집하는 값이 원래 결정과 다르면 판독기 측 검수 저장소의 같은 회차·버전 결정이 있어야 합니다. 이 결정은 capture의 human_decision에 visit_id, version, confirmed_text, review_source, panel_sha, field_sha를 담습니다. 일반 B3 세션은 원래 픽셀만 재현하며 새 사람 결정을 발급하지 않습니다. 확인 근거가 빠진 첫 정정값은 검사·CSV에는 남고 학습 표본에서 빠집니다. 기존 B3 기록이 자동승인뿐인 칸을 사람 검수라고 보내면 저장 요청이 거절되므로 선택에서 제외합니다.
- 날짜만 정정할 때는 같은 visit_id와 사진·기록부 목록, 새 request_key, 최신 expected_version, 변경 exam_date, results={}와 samples=[]를 보냅니다. 이전 확정 출력값과 첫 사진을 승계하고 새 샘플은 만들지 않습니다. 확정 버전과 적격 근거는 한 SQLite 트랜잭션으로 기록합니다.
- 같은 request_key 재시도는 최초 저장의 수집 설정을 사용합니다. 최초 OFF이면 검수 샘플 입력은 읽거나 저장하지 않으므로 재시도에서 samples의 내용만 달라도 원래 버전을 반환합니다. 날짜·출력 등 업무 입력이 달라지면 충돌합니다. 최초 ON이면 저장된 적격 필드 선택까지 대조하며 같은 요청을 재시도할 때 원본 사진을 다시 열지 않습니다. 쓰기 직전 설정이 바뀐 경우 COLLECTION_CHANGED로 다시 시도합니다. 재검수한 값은 새 request_key·expected_version으로 새 확정 버전을 만듭니다.
- 최초 ON의 선택 텍스트·필드가 재시도에서 바뀌어 해당 근거와 대조되지 않으면 ValueError입니다. SQLite에서 같은 키에 다른 업무 내용·선택 목록을 감지하면 B3Error(code="REQUEST_CONFLICT")입니다. 두 경우 입력을 확인하고 실제 정정일 때 새 키로 저장합니다.
- 기존 샘플은 조회할 수 있습니다. revision_verified=False인 샘플은 새 버전으로 다시 확인해야 ZIP 추출이 가능합니다. ZIP에는 선택한 manifest.json 항목과 images/{sha256}.png가 들어갑니다. 수집 기본값과 관계없이 기존 B3 칸 PNG·검수 이력·CSV/TXT 저장은 유지됩니다.
