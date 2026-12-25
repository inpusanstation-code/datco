# mqc · 제조 품질 이상 대응 Copilot

> mqc = **M**anufacturing **Q**uality **C**opilot (파이썬 패키지·명령어 이름)

> 공정 데이터에서 **이상을 먼저 알아채고**, 제조 문서에서 **근거를 찾아**, 조치 방법을 **인용과 함께** 제안한다.
> 그리고 각 단계가 얼마나 믿을 만한지 **실험 기록과 숫자**로 보여 준다.

📄 **결과 리포트 한 장**: [docs/report/index.html](docs/report/index.html) (내려받아 브라우저로 열기) · 계획: [docs/PLAN.md](docs/PLAN.md) · 작업 일지: [docs/WORKLOG.md](docs/WORKLOG.md) · 학습 노트: [docs/learning/](docs/learning/) · 실패 기록: [experiments/FAILURES.md](experiments/FAILURES.md)

## 문제
설비에 이상 신호가 뜨면 현장 담당자는 두 가지를 동시에 해야 한다. **"이게 진짜 위험한가?"** 를 판단하고, **"그럼 무엇을 해야 하나?"** 를 두꺼운 매뉴얼·절차서에서 찾아야 한다.
앞의 일은 센서 데이터 모델이, 뒤의 일은 문서 검색이 잘하는데, 보통 두 도구가 따로 논다. 그리고 둘 다 "얼마나 믿을 수 있는지"가 숫자로 나와 있지 않으면 현장에서 쓰지 않는다.

## 접근
```
센서 값 ─▶ ① 위험 점수 (그래디언트 부스팅 + 물리 변수)
        └▶ ② 원인 후보 (절차서 기준값과 비교하는 규칙)
                 │
                 ▼  원인별 질문 템플릿
           ③ 문서 검색 (BM25, 조항 단위) ─▶ ④ 조치 제안 (LLM, 조항 인용 필수 · 없으면 원문 발췌)
```
- **모델은 "얼마나", 규칙은 "왜"**: 점수만으로는 현장이 움직이지 않는다. 어느 기준을 얼마나 넘었는지를 절차서 조항으로 보여 준다.
- **인용 검사**: LLM 답의 `[DOC#조항]` 이 실제로 검색된 조항인지 코드로 확인한다. 지어낸 인용은 걸러진다.
- **LLM 교체 가능**: 자체 provider 인터페이스 하나로 Claude API / Claude 구독(CLI) / Gemini / Ollama / llama.cpp 를 환경 변수만 바꿔 쓴다. LLM이 없어도 원문 발췌로 동작한다.
- **실험 기록**: 모든 실험을 가설·git 커밋·지표와 함께 `experiments/runs.jsonl` 에 남기고, 틀린 가설과 실패는 `FAILURES.md` 에 따로 적는다.

## 기여 (내가 한 것)
- 데이터 점검으로 **AI4I 라벨 3종(HDF/PWF/OSF)이 공개 규칙으로 100% 재현됨**, **행 번호가 시간 순서이며 HDF가 한 구간에 몰려 있음**을 찾아냈다 → 행 번호·제품 ID를 입력에서 빼고, "처음 보는 시기" 분할을 보조 평가로 추가 ([데이터 카드](docs/DATA_CARD.md)).
- 평가 규칙을 먼저 고정했다: 층화 80/20 × 시드 5개, 주 지표 PR-AUC (고장 3.4%라 정확도는 무의미), 점검 예산 5% 재현율, 고장 유형별 재현율.
- 기준선 3종 → 물리 변수(동력·온도차·마모×토크) + 트리 모델로 개선, 놓친 고장과 오경보를 유형별로 분석했다.
- 가상 제조 문서 17편(조항 98개)과 평가 질문 47개(답 없는 질문 6개 포함)를 만들고, 검색 평가·LLM 채점·사람 채점 비교 도구를 만들었다.
- 위 둘을 잇는 Copilot(`mqc copilot`)과 결과 리포트 생성기를 만들었다. 테스트 65개, CI(Ubuntu + Windows).

## 결과와 한계
**이상 탐지** (PR-AUC, 시드 5개 평균 · 무작위 기준 0.036)

| 모델 | PR-AUC | 5% 예산 재현율 | 처음 보는 시기 PR-AUC |
|---|---|---|---|
| IsolationForest (비지도) | 0.086 | 0.162 | 0.192 |
| 로지스틱 회귀 | 0.441 | 0.562 | 0.396 |
| 그래디언트 부스팅 | 0.799 | 0.821 | 0.544 |
| **그래디언트 부스팅 + 물리 변수** | **0.891** | **0.868** | **0.912** |
| (참고) 물리 규칙 = 데이터 생성 규칙 | 0.928 | 0.903 | 0.984 |

- 물리 변수는 트리 모델에서 특히 "처음 보는 시기" 성능을 0.544 → 0.912로 올렸다. 로지스틱에는 거의 효과가 없었다 (F5).
- 놓친 고장은 대부분 공구 마모 고장(TWF, 200~240분 사이 무작위)과 원인 불명 고장으로, 센서로는 시점을 알 수 없다.

**문서 검색** (BM25, 답이 있는 질문 41개): hit@5 0.976, recall@5 0.919, MRR 0.898. 단, 여러 조항을 모아야 하는 질문은 recall@5 0.583 (F7). BM25 + LSA 하이브리드는 이 값을 0.688로 올렸지만 MRR은 0.875로 내려가 기본값은 BM25로 두었다 (F8).

**Copilot 경보 단계** (시드 0 테스트 2,000건): 적색 58건 전부 실제 고장, 황색 7.9%, 놓친 고장 1건.

**운영 관점 점검**
- 모델이 기대는 열 (순열 중요도): 회전수 > 온도차 > 동력 > 마모×토크. 원시 온도·토크는 파생 변수가 대신해 거의 0 (F9).
- 점검 예산을 비용으로: 놓친 고장이 점검보다 10배 비싸면 상위 3%, 50배면 11% 점검이 총비용 최소 ([표](docs/results/cost_budget.md)).
- 위험 점수 0.9 이상은 실제 고장 98%. 확률 보정은 순위 성능을 깎아 쓰지 않았다 (F10).

**한계 (꼭 같이 읽어 주세요)**
- AI4I 는 **합성 데이터**다. 고장 라벨 대부분이 공개된 규칙으로 만들어져 있어, 실제 공장 성능을 뜻하지 않는다. 적색 경보 정밀도 100%도 규칙 위반을 적색 조건에 넣었기 때문이라 그대로 자랑할 숫자가 아니다.
- 제조 문서와 평가 질문은 **AI가 작성한 가상 문서**다. 같은 계열 AI로 답하고 채점하면 점수가 부풀 수 있다 (사람 채점 비교 도구로 확인 예정).
- 아직 안 한 것: LLM 답변 품질 실측(도구는 완성), 임베딩 모델 검색, Claude vs 로컬 모델 비교, 반도체 데이터(SECOM) 실측 (코드 완성). 개발 환경에 LLM 키와 모델 다운로드 경로가 없어 로컬 PC에서 진행한다.

## AI 활용 범위와 검증 방법
이 프로젝트는 AI 코딩 도구(Claude Code)와 함께 만들었다. 대신 **AI가 만든 것은 전부 사람이 다시 확인할 수 있는 형태로** 남겼다.

| AI가 한 일 | 어떻게 검증했나 |
|---|---|
| 코드 작성 | 테스트 65개 + CI (Ubuntu/Windows). 실패한 채로 푸시한 1번은 작업 일지에 교훈으로 기록 |
| 실험 실행·결과 정리 | 모든 숫자는 `runs.jsonl` 에 git 커밋과 함께 기록, 리포트·표는 그 기록에서 자동 생성 |
| 가상 문서·평가 질문 작성 | `synthetic: true` 표시, 질문 형식 검증 테스트, 평가 오염 위험을 한계로 명시 |
| LLM 답변 채점 | 규칙 채점(인용 검사)과 병행, 사람 채점과의 일치도(Cohen's kappa) 비교 도구 |

모든 설계 결정의 이유와 확인 방법은 [작업 일지](docs/WORKLOG.md)에, 단계별 개념과 "직접 설명해 보기" 질문은 [학습 노트](docs/learning/)에 있다.

## 빠른 시작
```bash
uv sync --extra claude          # 임베딩 검색까지: uv sync --all-extras (torch 포함, 큼)
uv run pytest -q
uv run python scripts/download_data.py          # AI4I 2020 (UCI, CC BY 4.0)
```

## 제조 문서 RAG
```bash
uv run mqc rag search "공구 교체 기준"          # 검색만 (LLM 없이)
uv run mqc rag ask "공구는 언제 교체하나요?"     # 근거 조항을 인용해 답 (아래 LLM 설정 사용)
uv run python scripts/eval_retrieval.py         # 검색 평가 (Recall@k, MRR)
```

## 이상 대응 Copilot (이상 탐지 → 문서 근거 → 조치 보고서)
```bash
uv run mqc copilot --udi 587 --provider none       # LLM 없이: 원인 후보 + 근거 조항 발췌
uv run mqc copilot --udi 587 --provider claude-cli # LLM 이 인용을 달아 조치 작성
uv run python scripts/make_scenarios.py            # 시나리오 4개 보고서 → docs/results/d9_scenarios/
```

## LLM 고르기
`MQC_LLM_PROVIDER` 하나로 바꾼다. 코드는 그대로다.
**키는 명령어·파일에 직접 쓰지 않는다** (셸 기록과 git 에 남을 수 있음). `read -rs` 로 넣으면 화면에도 기록에도 안 남고 그 터미널에서만 유효하다.

| provider | 무엇 | 준비 | 실행 예 |
|---|---|---|---|
| `claude-cli` | Claude 구독(Pro/Max)으로, API 키 없이 | Claude Code 설치 후 `claude` 로 로그인 | `MQC_LLM_PROVIDER=claude-cli uv run mqc ask "안녕"` |
| `claude` (기본) | Claude API (`claude-opus-5-5`) | `ant auth login` 또는 `read -rs ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY` | `uv run mqc ask "안녕"` |
| `gemini` | Gemini API (`gemini-3.8-flash`) | `read -rs GEMINI_API_KEY && export GEMINI_API_KEY` | `MQC_LLM_PROVIDER=gemini uv run mqc ask "안녕"` |
| `ollama` | 로컬 Ollama (`localhost:11434`) | `ollama pull qwen3:8b` (서버가 안 떠 있으면 `ollama serve`) | `MQC_LLM_PROVIDER=ollama MQC_LLM_MODEL=qwen3:8b uv run mqc ask "안녕"` |
| `llamacpp` | 로컬 llama.cpp (`localhost:8080`) | `llama-server -m 모델.gguf --port 8080` | `MQC_LLM_PROVIDER=llamacpp uv run mqc ask "안녕"` |
| `local` | 그 밖의 OpenAI 호환 서버 (vLLM 등) | 서버 실행 | `MQC_LLM_PROVIDER=local MQC_LLM_MODEL=... MQC_LOCAL_URL=http://host:8000/v1 uv run mqc ask "안녕"` |
| `fake` | 테스트용, 네트워크 없음 | 없음 | `MQC_LLM_PROVIDER=fake uv run mqc ask "안녕"` |

### Windows PowerShell 에서
PowerShell 5 는 `&&` 와 `VAR=값 명령` 형식을 지원하지 않는다. 환경 변수는 `$env:` 로 먼저 넣고 실행한다.
```powershell
git pull; uv sync --extra claude

# Claude 구독
$env:MQC_LLM_PROVIDER = "claude-cli"; uv run mqc ask "안녕"

# Gemini: 키를 화면·기록에 남기지 않고 이 창에서만 쓰기
$k = Read-Host "GEMINI_API_KEY" -AsSecureString
$env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($k))
$env:MQC_LLM_PROVIDER = "gemini"; uv run mqc ask "안녕"

# Ollama
ollama pull qwen3:8b
$env:MQC_LLM_PROVIDER = "ollama"; $env:MQC_LLM_MODEL = "qwen3:8b"; uv run mqc ask "안녕"

# llama.cpp (다른 창에서: llama-server -m 모델.gguf --port 8080)
$env:MQC_LLM_PROVIDER = "llamacpp"; Remove-Item Env:MQC_LLM_MODEL -ErrorAction SilentlyContinue; uv run mqc ask "안녕"
```
`$env:` 로 넣은 값은 그 PowerShell 창을 닫으면 사라진다.

`claude` 를 못 찾는다는 오류가 나면 `(Get-Command claude.cmd).Source` 로 경로를 확인해 `$env:MQC_CLAUDE_BIN` 에 넣는다.

- 로컬 서버 주소가 기본값과 다르면 `MQC_LOCAL_URL` 로 바꾼다.
- **`claude-cli` 한계**: 구독 사용량 제한이 있어 질문 수백 개를 도는 대량 평가에는 맞지 않는다. 호출마다 CLI 를 새로 띄워 몇 초씩 걸린다. 개발·데모용으로 쓰고, 대량 평가는 API 나 로컬 모델로 돌린다. 환경에 `ANTHROPIC_API_KEY` 가 있어도 이 provider 는 그것을 빼고 실행해서 구독으로만 돈다. 파일·명령 도구는 모두 끈 상태(`--tools ""`)로 부른다.

## 데이터
[data/README.md](data/README.md) 참고. 공개 데이터와 직접 작성한 가상 문서만 사용한다.
