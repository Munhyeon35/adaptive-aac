# 온말 · Adaptive AAC

그림을 선택하면 의도에 맞는 다음 그림을 추천하고, 선택한 개념을 한국어 문장과 음성으로 전하는 **로컬 연구용 AAC 프로토타입**입니다.

원안: [Personalized AAC with LLM-Based Adaptive Prediction](https://docs.google.com/document/d/1OREAwXGHU4B_dt4vumBLO0tI30KbPHGEbdKrIRYUg6g/edit?tab=t.0). 제안서의 한 학기 프로토타입 범위를 기준으로 구현했습니다. 임상 검증이나 사용자 대상 효과 검증은 수행하지 않았습니다.

## 팀 환경 자동 설정

저장소 루트에서 Python 3.11 이상으로 실행하세요. Intel Mac은 Python 3.11 또는 3.12를 사용합니다.

```bash
python setup_team.py --serve
```

저장소의 `setup_local.py`를 사용해 Apple Silicon은 MLX, 나머지는 Transformers 환경을 설치합니다. 공유 파일을 지정하지 않으면 저장소의 합성 데이터로 추천 모델을 로컬에서 학습합니다. 처음에는 모델 다운로드와 학습에 시간이 걸립니다. 로컬 학습 결과는 기기별로 달라질 수 있습니다. 기존 모델은 검증 후 교체하고 이전 설정은 `var/active-model.*.backup.json`에 보관합니다.

Apple Silicon에서는 `python setup_team.py --serve`가 추천용과 문장용 MLX 어댑터를 따로 학습합니다. 문장용은 합성 데이터로 400회 학습한 뒤 별도 검증에서 선택 의미 검사 통과율이 학습 전보다 높고 60% 이상일 때 활성화합니다. 문장 생성 시 선택한 그림과 상황을 사용합니다. 초안이 검사에 실패하면 동작을 먼저 선택한 일부 요청은 한국어 어순으로 한 번 더 생성합니다. 화면에 AI 초안인지 그림 이름을 표시한 것인지 안내합니다. 기존 추천 전용 설정은 `run.py`만 실행해도 유지됩니다.

팀에서 같은 가중치를 사용하려면 팀의 PEFT ZIP을 지정하세요. 이 모드는 Apple Silicon에서도 Transformers를 씁니다. URL 설치는 팀이 공유한 SHA-256이 필요합니다.

```bash
python setup_team.py --adapter /path/to/adapter.zip --serve
python setup_team.py --adapter "$AAC_TEAM_ADAPTER" --sha256 "$AAC_TEAM_SHA256" --serve
```

환경 변수 `AAC_TEAM_ADAPTER`, `AAC_TEAM_SHA256`도 지원합니다. 검증된 설치를 다시 실행하면 학습 입력과 활성 설정을 비교하고 실제 추천과 재추천을 확인합니다. 강제로 다시 설치하려면 `--rebuild`를 추가하세요. 모델과 설치 캐시는 Git이 무시하는 `var/`에 저장합니다. 서버를 시작하지 않고 설정하려면 `--serve`를 빼세요. 별도로 지정한 `AAC_LOCAL_MODEL` 설정은 서버 실행 시 활성 모델보다 우선합니다.

후보를 채점하는 로컬 모델은 사용자가 고른 순서와 상황, 확정 이력, 어휘 태그 및 합성 학습 예제에서 계산한 연속 선택 빈도를 활용합니다. 이 정보로 후보를 좁힌 뒤 모델 순위와 결합합니다. `scripts.benchmark_model`은 이 보정을 제외한 모델 자체를 측정합니다. 합성 예제와 겹치는 앱 시나리오 결과는 개발 점검용입니다.

## 바로 실행

기본 그림판과 기본 추천(개인 사용량 + 고정 순서)은 Windows·macOS·Linux에서 Python **3.11 이상**과 서버 패키지(FastAPI, uvicorn)만 있으면 됩니다. 아래의 **로컬 모델 설치**를 완료하면 Qwen 추천을 사용합니다.

```bash
git clone https://github.com/Munhyeon35/adaptive-aac.git
cd adaptive-aac
python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # Windows: .venv\Scripts\python
python run.py
```

브라우저에서 **http://localhost:8765**를 여세요. API 문서(Swagger)는 **http://localhost:8765/docs**에 있습니다. 종료는 `Ctrl+C`입니다.

macOS·Linux에서 `python` 명령이 없다면 `python3`, Windows에서는 `py -3.11`을 사용하세요. 비공개 저장소이므로 clone하려면 저장소 접근 권한이 필요합니다. 어떤 폴더에서든 자신의 clone 경로로 실행할 수 있습니다.

```bash
python /path/to/adaptive-aac/run.py
```

`run.py`는 활성 모델에 맞는 `.venv-mlx` 또는 `.venv-torch` 가상환경을 자동으로 사용하고, 없으면 `.venv`를 사용합니다. 모델 가상환경에도 서버 패키지가 함께 설치됩니다. 기본 기능에는 모델 설치가 필요하지 않습니다.

1. `먹고 싶어요` → `빵`을 고릅니다.
2. **문장으로 만들기**를 눌러 `빵을 먹고 싶어요.`를 확인합니다.
3. 필요하면 문장을 직접 고친 뒤 **이 문장으로 전달하기**를 누릅니다.
4. 큰 글자로 보여 주거나 **소리로 읽기**를 누릅니다. 음성은 자동 재생되지 않습니다.

추천에 원하는 그림이 없으면 **다른 그림 추천**, 분류 탭, **전체 그림 보기**를 사용하세요. `처음부터`로 새 메시지를 시작하면 기본 그림판 모드로 전환할 수 있습니다.

포트 충돌 시 `.env`에 `AAC_PORT=8766`을 설정하고 `python run.py`로 실행합니다. 프로그램은 `127.0.0.1`에만 바인딩하므로 다른 기기에서는 접속할 수 없습니다.

## 구현 기능

- 7개 분류, 47개 고정 어휘와 한국어 이름, 그림 버튼. 초기 그림은 시제품용 시스템 이모지입니다.
- 선택 순서·상황·확정한 이전 메시지를 이용한 다음 그림 6개 추천.
- 추천 새로고침, 전체 어휘 검색, 분류 탐색, 개별 취소·되돌리기·초기화.
- 한국어 조사와 부정·추가 요청을 반영한 문장 조합, 사용자의 문장 수정·확정.
- 큰 글자 전달 화면과 브라우저 SpeechSynthesis 기반 읽기·중지.
- SQLite 개인화 이력, 이전 메시지 다시 표시, JSON 내보내기·삭제.
- 동적 추천 / 고정 그림판 비교, 확정한 메시지별 선택 동작 수·작성 시간 기록.
- 선택적 OpenAI LLM 추천, 제한된 JSON Schema 출력, 잘못된 결과·시간 초과 시 재시도 안내.
- 합성 시나리오 평가와 다음 그림 예측용 supervised JSONL 준비 도구.

## LLM 추천 연결

### 로컬 모델 설치: Qwen 다운로드 + 파인튜닝 + 실행

clone한 폴더에서 다음 명령을 실행합니다. 패키지와 공개 모델을 받는 동안 인터넷이 필요하며, 설치 후 추천은 로컬에서 동작합니다. API 키는 필요하지 않습니다.

```bash
python setup_local.py --serve
```

운영체제에 맞는 환경 설치, Qwen2.5-0.5B-Instruct 다운로드, 기본 80회 학습, 저장된 어댑터 재로딩·평가, 활성화, 서버 실행을 순서대로 수행합니다.

| 환경 | 자동 선택 | 추론·학습 |
| --- | --- | --- |
| Apple Silicon Mac | MLX | 4비트 추론 + QLoRA |
| Windows / Linux, CUDA 사용 가능 | Transformers + PyTorch + PEFT | NF4 4비트 추론 + QLoRA |
| Windows / Linux, CUDA 없음 | Transformers + PyTorch + PEFT | CPU FP32 추론 + LoRA |
| Intel Mac | Transformers + PyTorch 2.2.2 + PEFT | CPU FP32 추론 + LoRA; Python 3.11 또는 3.12 필요 |

Windows·Linux는 우선 x86-64 환경을 대상으로 합니다. CUDA 사용 여부는 설치된 PyTorch와 드라이버로 판별합니다. CUDA를 사용하려면 [공식 PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에 맞는 빌드를 `.venv-torch`에 설치해야 할 수 있습니다. CPU 학습은 GPU보다 느리고, FP32 모델은 4비트 모델보다 메모리를 더 사용합니다. 설치와 CUDA 문제 해결은 [로컬 모델 안내](docs/local-model.md)를 확인하세요.

다음 그림 추천 학습 자료는 `scripts/synthetic_data.py`의 `development_records()`가 모읍니다. 직접 작성한 합성 그림 순서(`data/recommend.synthetic.json`: 사람·감정·시간·질문·생활 루틴·인사 등), 합성 문장 데이터의 선택 순서, 명시적 템플릿을 합칩니다. 템플릿은 핵심 어휘만 씁니다(Mulberry 음식·장소 하나마다 한 줄씩 만들던 템플릿 때문에 "먹고 싶어요" 다음 정답이 설탕·와인 같은 그림으로 채워졌습니다). 정답 목록은 빈도순이라, 직접 쓴 순서는 흔한 답(밥, 빵, 물 …)을 여러 번 넣어 앞에 오게 합니다. 실제 사용 기록을 자동으로 읽지 않습니다. MLX 어댑터와 PEFT 어댑터는 서로 다른 형식입니다. 학습하지 않고 팀원이 학습한 Transformers(PEFT) 어댑터를 받아 쓸 수도 있습니다(아래 "학습한 어댑터 공유").

모델과 어댑터는 `var/`, 패키지는 `.venv-mlx/` 또는 `.venv-torch/`에 저장합니다. 모두 Git에서 제외됩니다. 실행마다 별도의 `var/local-runs/<실행 ID>/`가 생겨 학습 로그, 패키지 버전, 모델 리비전, 데이터 분리 해시, 학습 전후 지표를 보존합니다. 실패하면 중단하고 새 모델을 활성화하지 않습니다. 저장된 어댑터로 유효한 추천을 최소 한 건 생성해야 활성화하며, 이는 품질이나 효과가 검증되었다는 뜻이 아닙니다.

Apple Silicon의 MLX는 추천할 때 허용된 그림 ID의 첫 토큰을 채점한 뒤 상위 16개까지 전체 ID와 닫는 따옴표의 확률을 비교합니다. 기존 어댑터는 원래 ID를, 프롬프트 버전 2는 짧은 ID를 사용합니다. 재학습 없이 서버를 재시작하면 적용됩니다. 로컬에서 `.venv-mlx/bin/python -m unittest discover -s tests -p test_mlx_ranking.py`로 점수 계산을 확인할 수 있습니다.

학습한 모델은 다음 실행부터 자동으로 사용되고 추천 표시가 **내 기기 AI 추천**으로 바뀝니다. 기존 추천 후보가 한 화면보다 적으면 남은 칸에 한해 아직 보지 않은 그림을 같은 분류 안에서 추가로 채점합니다. AI 응답 오류나 시간 초과 시 맞춤 추천 화면에 기본 카드를 대신 표시하지 않고 재시도 버튼을 보여 줍니다. 클라우드 추천을 명시적으로 켜면 해당 설정이 우선합니다. 문장 학습이 끝나지 않은 모델은 다음 그림 예측에만 쓰입니다. 이때 문장은 선택한 라벨을 그대로 이어 붙인 초안으로 보여 줍니다.

```bash
# 데이터 준비만 실행 (다운로드/학습 없음)
python setup_local.py --prepare-only

# CPU 환경을 명시해 설치·학습·실행 (Apple Silicon에서도 가능)
python setup_local.py --backend transformers --device cpu --training lora --serve

# 이미 CUDA PyTorch가 설치된 환경에서 QLoRA 실행
python setup_local.py --backend transformers --device cuda --training qlora --serve

# 검토한 내보내기 자료로 실제 로컬 학습
python setup_local.py --data /path/to/aac-interactions.json --iters 100

# 기존 활성 모델을 바꾸지 않고 다른 백엔드를 학습·평가
python setup_local.py --backend transformers --device cpu --no-activate

# 다음 그림 추천과 문장 생성을 한 어댑터로 함께 학습 (Transformers 전용)
python setup_local.py --backend transformers --device cpu --training lora --sentences --no-activate
```

`--sentences`는 `data/sentences.synthetic.json`(직접 작성한 합성 문장, 부정·거절 문장 포함)만으로 문장 예제를 만듭니다. 규칙으로 만든 템플릿 문장은 더 이상 섞지 않습니다. 학습 후 `after-sentences.json`에 문장 검증 통과율이 기록되고, 학습 전보다 좋아지면서 0.6 이상일 때만 모델 설정에 `"tasks": ["recommend", "sentence"]`가 들어갑니다. 이 항목이 없는 기존 모델은 추천 전용이고, 문장은 라벨을 그대로 이어 붙인 초안으로 보여 줍니다. 학습 전 시험은 `.env`에 `AAC_LOCAL_SENTENCE=1`(강제로 끄기는 `0`)로 할 수 있습니다. 모델 문장은 항상 제안일 뿐이며, 고른 그림이 모두 들어가고("…고 싶어요"와 함께 고른 "주세요"는 생략 가능) 부정이 유지된 문장만 보여 주고 사용자가 확정해야 저장됩니다.

### 학습한 어댑터 공유 (팀원은 학습 없이 설치)

CPU에서 학습은 몇 시간이 걸리므로, 한 사람이 학습한 어댑터를 팀원이 받아 쓸 수 있습니다. 가중치는 git에 올리지 않습니다(`var/`는 무시됨). 압축 파일은 GitHub Release나 공유 드라이브로 전달하세요.

```bash
# 학습한 사람: 활성 모델의 어댑터를 압축 (약 33 MB, var/shared/에 생성)
python -m scripts.shared_adapter export
# 특정 학습 결과를 고를 때
python -m scripts.shared_adapter export --run-dir var/local-runs/<실행 폴더>

# 받는 사람: 환경 설치 + 기본 모델 다운로드 + 검증 + 활성화
python setup_local.py --install-adapter adaptive-aac-adapter-<실행 폴더>.zip --serve
```

압축 파일에는 어댑터, 기본 모델 이름과 고정 리비전, 프롬프트 형식, 학습 데이터 매니페스트, SHA-256 체크섬만 들어갑니다. 이 컴퓨터의 경로는 넣지 않습니다. 설치할 때 체크섬과 기본 모델(지원 목록만 허용)을 확인하고, 기본 모델을 같은 리비전으로 내려받습니다. 그다음 실제 서빙 워커로 음식·음료·통증의 첫 추천과 재추천을 검증하고 문장 기능이 있으면 문장도 1회 검증한 뒤에만 활성 모델을 바꿉니다. 기존 설정은 `var/active-model.<시각>.backup.json`으로 남습니다. 공유 어댑터는 Transformers로 실행되므로 Windows·Linux·Intel Mac·Apple Silicon 모두 같은 파일을 씁니다. Apple Silicon은 MLX 대신 CPU로 동작합니다.

설치가 완료된 다음부터는 `python run.py`만 실행하면 됩니다. 기본 주소는 `http://localhost:8765`이고 모델 추천은 **내 기기 AI 추천**으로 표시됩니다. 모델 없이 기본 추천만 쓰려면 `.env`에 `AAC_LOCAL_MODEL=off`를 설정하세요. 최초 설치는 패키지·모델 다운로드 때문에 더 오래 걸릴 수 있습니다.

### 선택적 클라우드 추천

```bash
cp .env.example .env
```

`.env`에 본인의 키와 사용할 모델 ID를 넣고 서버를 다시 실행하세요.

```dotenv
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-4o-mini
AAC_PORT=8765
AAC_DB_PATH=var/aac.sqlite3
```

그 다음 앱의 **설정 → AI 맞춤 추천 사용**을 켭니다. 키만 설정했을 때는 외부 호출을 하지 않습니다. 기본 예시 모델 외에도 Responses API와 해당 JSON Schema를 지원하는 모델 ID를 지정할 수 있습니다. 계정에서 해당 모델을 사용할 수 있어야 합니다.

LLM에 보내는 데이터는 현재 선택한 그림, 사용자가 고른 상황, 최근 확정한 그림 순서 최대 12건, 허용 어휘입니다. 이름·사용자가 직접 수정한 문장·프로필 토큰은 보내지 않습니다. 키는 서버에서만 읽고 `.env`는 Git에서 제외합니다. API 요청은 `store: false`를 사용하며 공급자의 데이터 처리 정책이 별도로 적용됩니다.

추천 결과는 서버가 허용 ID·중복·개수·이미 선택한 그림·제외한 그림을 다시 검증합니다. 문장은 서버가 선택 개념으로 만든 후보 중 하나만 모델이 고를 수 있게 하여 추가 의미를 생성하지 않도록 제한했습니다. 임의의 복합 개념은 원래 그림 이름을 그대로 보존하며 사용자가 문장을 수정할 수 있습니다.

구현 근거: [OpenAI Structured Outputs 공식 문서](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses). 실제 유료 API 호출은 구현 검증 과정에서 수행하지 않았으며, 테스트는 모의 응답을 사용합니다.

## 구글 로그인

로그인은 선택 사항입니다. 로그인하지 않아도 모든 기능을 쓸 수 있고, 로그인하면 다른 기기에서도 기록과 맞춤 추천을 이어서 씁니다. 처음 로그인할 때 그 기기의 익명 기록이 계정으로 옮겨집니다.

`.env`에 Google OAuth 클라이언트(웹 애플리케이션 유형) 값을 넣으면 화면에 로그인 버튼이 나타납니다. 값이 없으면 버튼이 숨겨집니다.

```bash
GOOGLE_CLIENT_ID=...
GOOGLE_CLIENT_SECRET=...
# 배포 시: 리디렉션 URI와 Secure 쿠키 기준이 되는 공개 주소
AAC_PUBLIC_URL=https://aac.example.com
```

Google Cloud Console의 승인된 리디렉션 URI에 `<공개 주소>/auth/google/callback`을 등록합니다(로컬은 `http://localhost:8765/auth/google/callback`). 시크릿은 Git에 올리지 말고 서버에는 별도 경로로 전달하세요.

## 테스트와 평가

`requirements-dev.txt`를 설치한 `.venv`에서 핵심 테스트 실행:

```bash
.venv/bin/python -m unittest discover -s tests -v
python3 -m scripts.evaluate --output artifacts/evaluation.json
python3 -m scripts.prepare_training data/scenarios.json --output artifacts/synthetic-training.jsonl
```

테스트는 추천 범위·개인화·재추천·부정 표현·잘못된 모델 응답·SQLite 저장·프로필 분리·중복 저장 방지·HTTP 입력 검증·외부 Origin 차단을 확인합니다. FastAPI `TestClient`로 실제 앱을 메모리에서 실행하므로 테스트에 포트가 필요하지 않습니다. `pytest`를 선호하면 `requirements-dev.txt`로 설치한 뒤 동일 테스트를 실행할 수 있습니다.

선택적 화면 테스트는 Node 20+와 설치된 Chromium이 필요합니다. 런타임 앱은 Node를 사용하지 않습니다.

```bash
CHROMIUM_PATH=/absolute/path/to/chromium node scripts/browser-test.mjs
CHROMIUM_PATH=/absolute/path/to/chromium node scripts/browser-mypage-test.mjs
```

마이페이지 테스트는 브리지의 테스트 전용 가짜 Google 로그인(`--fake-google`)으로 로그인 흐름까지 실행합니다. 브라우저 테스트는 CDP 파이프와 임시 SQLite DB를 사용하며, 실제 HTTP 처리기를 통해 화면 선택→문장 생성→확정→이력, 전체 어휘 페이지 이동, 취소, 기본 그림판, 모바일 너비, 설정과 삭제를 검사하고 `artifacts/`에 화면을 저장합니다. Python 경로는 `PYTHON`으로 지정할 수 있습니다(예: `PYTHON=.venv/bin/python`). 브라우저 실행 권한이 제한된 환경에서는 실행되지 않을 수 있습니다.

비전 LLM은 AAC 연구를 참고한 두 사용자 유형으로 실제 브라우저 화면을 보고 카드 선택과 탐색을 판단합니다. 맞춤 추천과 기본 그림판에서 카드 노출 수, 전달 시간, 의도 전달 점수(5점 만점)를 기록합니다. 실행에는 로그인된 Codex CLI가 필요합니다.

```bash
PYTHON=.venv/bin/python CHROMIUM_PATH=/absolute/path/to/chromium make evaluate-agent
```

확정한 메시지의 카드 노출 수와 작성 시간은 JSON 내보내기(마이페이지 또는 설정)와 `/api/history`에서 확인할 수 있습니다. 합성 사용자 설정, 채점 기준, 로컬 Qwen 평가 실행법은 [평가·학습 안내](docs/evaluation.md)를 확인하세요.

## 학습 데이터와 파인튜닝

설정에서 내보낸 `aac-interactions.json`을 검토한 뒤 변환합니다.

```bash
python3 -m scripts.prepare_training /path/to/aac-interactions.json --output var/training.jsonl
```

도구는 `(이전 선택 그림 → 실제 다음 선택 그림)` 예제를 만들고 같은 예제는 중복 제거합니다. 이름·프로필 ID·자유 입력 문장은 학습 예제에 넣지 않습니다. 동일 문장 중복에 따른 가중치 학습이 필요하면 별도로 표본 설계를 해야 합니다.

실제 학습은 위 `setup_local.py` 경로로 실행할 수 있습니다. 기본 합성 데이터는 학습 동작 확인용이며 실제 사용자에 대한 효과의 근거가 아닙니다. 참가자 자료를 사용할 때는 검토·동의된 데이터와 참가자/세션 단위 분리가 별도로 필요합니다. 기존 JSONL 내보내기는 클라우드 학습 입력을 준비하는 경로이며, 로컬 학습은 동일한 어휘를 더 짧은 전용 프롬프트로 변환합니다. 데이터 업로드나 유료 학습 작업은 자동 실행하지 않습니다.

## 구조

```text
aac/                 Python API, 추천, 문장, LLM 어댑터, SQLite
web/                 한국어 화면 (HTML / CSS / JavaScript)
data/scenarios.json  합성 평가 시나리오
scripts/             평가, 학습 데이터 준비, 선택적 브라우저 테스트
tests/               도메인·API 자동 테스트
docs/                기능 대응표, 평가 설계
var/                 로컬 DB / 사용자 데이터 (Git 제외)
artifacts/           생성한 평가 / 학습 파일 / 화면 (Git 제외)
```

설계 설명과 API 계약은 [구현 안내](docs/implementation.md)에 있습니다.

## 현재 범위

한국어 단일 언어, 단일 로컬 컴퓨터 사용을 전제로 합니다. 브라우저별 익명 프로필 토큰으로 기록이 분리되며 서비스용 계정 인증은 없습니다. localhost와 127.0.0.1은 브라우저 저장 공간이 다르므로 같은 주소로 접속하세요. 브라우저 저장 공간을 삭제하면 기존 프로필 기록에 UI로 다시 접근할 수 없습니다. `var/aac.sqlite3`를 백업하면 서버 데이터는 보존됩니다.

실제 배포 전에는 사용자·보호자와의 어휘/그림 검증, 정식 AAC 심볼 라이선스 검토, 접근성 사용자 테스트, 인증·운영 서버 설계가 필요합니다. 시스템 이모지는 기기마다 모양이 다르며 임상용 AAC 심볼을 대체하는 검증된 자료가 아닙니다. TTS는 기기의 한국어 음성 설치 및 브라우저 지원에 따라 달라지고, 해당 기기의 음성 서비스 정책을 따릅니다.
