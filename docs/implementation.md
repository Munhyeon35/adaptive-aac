# 제안서와 구현 대응

원안: [Capstone Design – AAC](https://docs.google.com/document/d/1OREAwXGHU4B_dt4vumBLO0tI30KbPHGEbdKrIRYUg6g/edit?tab=t.0), 2026-10-16 확인. 팀원의 개인정보는 저장소에 복사하지 않았습니다.

| 제안서 항목 | 구현 | 주요 파일 |
| --- | --- | --- |
| Adaptive Symbol Selection Interface | 6개 추천 그림, 분류 탐색, 전체 어휘 | `web/app.js`, `web/index.html` |
| Context-Aware Next-Symbol Recommendation | 현재 선택 + 상황 + 확정 이력, 선택적 LLM | `aac/prediction.py`, `aac/llm.py` |
| User Intent Tracking | 순서 있는 선택 상태, 개별 삭제·되돌리기, 오래된 비동기 응답 무시 | `web/app.js` |
| Restricted Vocabulary Recommendation | 47개 ID 열거형과 서버 재검증 | `aac/vocabulary.py`, `aac/prediction.py` |
| Sentence Generation | 한국어 조사/부정/추가 요청, 제약된 후보 선택, 사용자 편집 | `aac/sentences.py` |
| Text and Speech Output | 큰 글자 출력, 명시적 TTS 실행·중지 | `web/app.js` |
| Recommendation Refresh | 기존 문맥 유지, 직전 추천 제외, 전체 순회 후 처음으로 | `aac/prediction.py`, `web/app.js` |
| Personalized Prediction | 확정된 그림 순서와 빈도 기반 개인화, 프로필별 분리 | `aac/storage.py` |
| Prompt-Based Alignment | 제한 어휘·사용자 주도·문맥 데이터를 구분하는 프롬프트 | `aac/llm.py` |
| Fine-Tuning | JSONL 준비, 로컬 Qwen 다운로드·QLoRA 실행·전후 평가·어댑터 연결; 실제 학습은 설치 제한으로 미완료 | `setup_local.py`, `scripts/train_local.py` |
| Evaluation | 고정 그림판, 실제 상호작용 집계, 합성 시뮬레이션 | `scripts/evaluate.py` |

## 데이터 흐름

```mermaid
flowchart LR
  A[사용자가 그림 선택] --> B[선택 순서와 상황]
  B --> C[기본 의미 연관 점수]
  D[(확정 이력 / SQLite)] --> C
  C --> E{AI 추천 사용 설정}
  E -->|켜짐 + 서버 키| F[제한된 어휘로 LLM 추천]
  F --> G[결과 검증]
  G -->|정상| H[추천 그림 6개]
  G -->|오류 / 시간 초과| C
  E -->|꺼짐| H
  H --> A
  B --> I[한국어 문장 후보]
  I --> J[사용자 확인 / 수정]
  J --> D
  J --> K[화면 표시 / 직접 음성 실행]
```

추천 순위는 모델(로컬 Qwen 또는 opt-in 클라우드)이 정합니다. 손으로 작성한 의미 규칙(태그 가중치, 시작 그림 보너스, 상황별 보너스)은 사용하지 않습니다. 모델이 없거나 실패하면 기본 추천을 보여 줍니다. 기본 추천은 개인 사용량 점수(아래)만 반영하고, 나머지는 고정된 어휘 순서를 따릅니다. UI 순서가 요청마다 무작위로 바뀌지 않습니다.

어휘 태그는 **모델에 보낼 후보(최대 80개)를 고르는 데만** 씁니다(`model_candidates`). 후보 자리는 이 순서로 채웁니다. 1) 이 사용자가 같은 위치에서 확정한 그림, 2) 핵심 보드 50개, 3) 선택한 그림과 태그로 연결된 Mulberry 그림. 이 순서는 기본 추천 화면의 순위에는 쓰지 않습니다.

분류를 사용자가 직접 고르면 후보도 그 분류 안에서만 고릅니다. 첫 화면의 의도 타일(예: "엄마·아빠")로 그림을 고른 경우에는 화면이 그 분류를 이어서 보여 주는데, 이때 요청에 `soft_category: true`가 붙습니다. 그러면 선택이 있는 동안 핵심 보드 50개가 후보에 그대로 남고, 분류 그림은 남은 자리를 태그 연결이 강한 순서로 채웁니다. "부모" 다음에 "이모"보다 "도와주세요"가 오는 경우가 많기 때문입니다. 모델이 답한 그림 뒤의 자리도 같은 후보 순서(개인 기록, 핵심어)로 채웁니다. 모델 없이 보이는 기본 추천은 어느 경우든 분류를 따릅니다. 한 화면에는 같은 라벨이 한 번만 나옵니다("의사"는 Mulberry 그림이 넷입니다). 나머지는 전체 그림판에서 고를 수 있습니다.

**로컬 모델 프롬프트 형식.** 매니페스트의 `recommend_prompt`가 어댑터가 학습한 형식을 기록합니다. 키가 없으면 1입니다(2026-12-08 이전 어댑터 전부). 형식 1은 `allowed`를 `{ID: 한국어 라벨}`로 보냅니다(후보 80개에 약 670토큰). 형식 2는 짧은 ID의 정렬된 목록만 보냅니다. `mulberry:pork_chop`은 `pork_chop`으로 쓰고, 핵심 ID와 이름이 겹치는 `mulberry:hungry`·`mulberry:thirsty`만 전체 ID를 씁니다. 추천 프롬프트가 평균 약 730토큰에서 약 250토큰으로 줄어 CPU 프리필이 빨라집니다. 응답의 짧은 ID는 어휘 ID로 되돌린 뒤 후보 목록으로 검증하며, 저장·API에 쓰는 어휘 ID는 바뀌지 않습니다.

**후보 순위 매기기.** Transformers 백엔드에서 형식 2 어댑터는 답을 생성하지 않고, 후보마다 답의 첫 ID일 확률(`{"ids": ["` 다음)을 계산해 순서를 정합니다(`aac/torch_model.py`의 `rank_continuations`). 한 번의 프리필로 모든 후보를 첫 토큰으로 채점하고, 상위 16개만 프롬프트 KV 캐시를 공유한 한 배치로 끝까지 채점합니다. 탐욕적 생성은 대개 ID 하나에서 멈춰 나머지 칸을 고정 순서가 채웠는데, 이 방식은 6칸 모두를 모델 순서로 채웁니다. 합성 test 82개에서 모델 6칸 적중률이 0.26에서 0.45로, p50이 1.9초에서 1.7초로 바뀌었습니다. MLX와 형식 1 어댑터는 기존처럼 생성합니다. 시스템 프롬프트의 KV는 한 번 계산해 재사용합니다(`PrefixCache`, 출력 동일).

문장은 모델이 씁니다. 모델 문장은 `validate_sentence`를 통과해야 합니다. 선택한 뜻이 모두 들어 있어야 하고(예외: "…고 싶어요" 그림과 "주세요"를 함께 고르면 "싶어요"가 남아 있는 한 겹치는 "주세요"는 빠져도 됩니다. `놀고 싶어요 + 장난감 + 주세요` → `장난감 가지고 놀고 싶어요.`), 부정을 빼거나 더하면 안 되며, 내용을 지어내지 않아야 합니다. 모델이 없거나 검증에 실패하면 문법을 추측하지 않습니다. 선택한 라벨을 순서대로 그대로 이어 붙여 초안으로 보여 줍니다(`eat + bread + not` → `먹고 싶어요. 빵. 싫어요 / 안 할래요.`). 사용자는 초안을 직접 고친 뒤 확정합니다.

### 개인 사용량 가중치

확정된 메시지만 사용합니다. 모든 항은 사용 횟수에 따라 포화하고 메시지 안의 위치에 묶여 있으므로, 한 심볼이 무관한 화면을 차지하지 않습니다. 전체 사용 빈도(`symbols`)는 집계는 하지만 순위에는 쓰지 않습니다. 사용 횟수는 최근일수록 크게 세며 30일마다 절반이 됩니다.

| 항 | 의미 | 점수 |
| --- | --- | --- |
| `starts` | 첫 그림 (선택 없음) | `12 × n / (n + 2)` |
| `transitions` | 마지막 그림 다음 선택 | `12 × n / (n + 2)` |
| `continuations` | 두 그림 이상 정확한 접두 다음 선택 | `6 × n / (n + 1)` |

같은 위치에서 한 번 확정한 심볼은 다음부터 그 위치의 기본 추천 상단에 옵니다. 이력이 없으면 고정된 어휘 순서를 그대로 씁니다.

**DB 연동 규격.** `recommend(..., usage=...)`는 `aac.prediction.usage_profile(history)`와 같은 dict를 받습니다. 키는 생략할 수 있으며 값은 감쇠가 적용된 사용 횟수입니다.

```python
{"symbols": {"rice": 3.2}, "starts": {"eat": 2.0},
 "transitions": {"eat": {"rice": 2.5}}, "continuations": {("eat", "rice"): {"more": 1.0}}}
```

집계 테이블은 `(profile_id, kind, previous_key, symbol_id, weight, updated_at)` 형태면 충분합니다. 확정 시 `weight = weight × 0.5^(경과일/30) + 1`로 갱신하고, 읽을 때 같은 식으로 현재 시점까지 감쇠합니다. `/api/history/clear`는 이 집계도 함께 삭제해야 합니다. 연결 전까지 서버는 최근 확정 이력 100건에서 같은 dict를 계산합니다.

## API

모든 POST 요청은 `Content-Type: application/json`을 사용합니다. 초기 정보와 프로필 생성을 제외한 요청에는 `X-Profile-ID` 헤더가 필요합니다. 응답은 UTF-8 JSON입니다.

| Method | 경로 | 입력 / 결과 |
| --- | --- | --- |
| GET | `/api/bootstrap` | 어휘, 분류, 서버 LLM 연결 가능 여부 |
| POST | `/api/profiles` | `{name}` → 로컬 프로필 ID |
| GET / POST | `/api/profile` | 이름 / `cloud_enabled` 설정 |
| POST | `/api/recommend` | `{selected, category?, soft_category?, context?, excluded?}` → `symbols`, `source`, `remaining` |
| POST | `/api/sentence` | `{selected}` → `sentence`, `alternatives`, `source` |
| POST | `/api/confirm` | `{id, selected, sentence, mode, context, selection_count, elapsed_ms}` → 저장 결과 |
| GET | `/api/history` | 최근 100개 메시지와 모드별 전체 집계 |
| GET | `/api/export` | 최대 10,000개 메시지, 직접 쓴 문장 포함, 프로필 ID 제외 |
| POST | `/api/history/clear` | 현재 프로필의 저장 이력 삭제 |

`context`: `any`, `home`, `school`, `meal`. `mode`: `adaptive`, `static`. `source`: `local`(기본 추천/라벨 초안), `llm`(클라우드), `local_llm`(로컬 모델), `fallback`. 선택 그림은 중복 없이 최대 12개, 확정 문장은 최대 300자입니다. 생성과 추천은 이력을 저장하지 않습니다. 메시지 UUID는 재시도 시 중복 저장을 방지합니다.

## 로컬 데이터 경계

- 앱은 loopback 주소에만 바인딩하고 Host·Origin을 확인합니다. 다른 웹사이트에서의 사용 기록 읽기/쓰기를 차단합니다.
- 정적 자산은 명시된 네 파일만 서빙합니다. `.env`, DB, 저장소 파일을 웹으로 노출하지 않습니다.
- 프로필 ID는 로컬 브라우저의 bearer token처럼 사용됩니다. 프로덕션 인증 체계는 아닙니다.
- SQL은 매개변수화하고 사용자 문자열은 DOM의 `textContent`/`value`로 표시합니다.
- LLM 연결 실패는 기본 추천(개인 사용량 + 고정 순서)으로 돌아갑니다. API 서버 연결이 끊겼을 때 이미 불러온 전체 어휘는 탐색할 수 있지만 문장 생성/저장은 서버가 필요합니다.
- 요청 본문 20KB, 클라우드 모델 응답 128KB·호출 8초, 로컬 모델 생성 25초, 브라우저 추천 요청 35초·다른 요청 12초로 제한합니다.
- 사용 기록·키·생성물은 Git에서 제외합니다. 데이터 이동과 학습 제출은 사용자 작업으로 남겨 둡니다.
