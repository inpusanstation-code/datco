# mqc · 제조 품질 이상 대응 Copilot

> mqc = **M**anufacturing **Q**uality **C**opilot (파이썬 패키지·명령어 이름)

> 공정 데이터에서 **이상을 먼저 알아채고**, 제조 문서에서 **근거를 찾아**, 조치 방법을 **인용과 함께** 제안한다.
> 그리고 각 단계가 얼마나 믿을 만한지 **실험 기록과 숫자**로 보여 준다.

🚧 개발 중 (2026-12). 계획: [docs/PLAN.md](docs/PLAN.md) · 작업 일지: [docs/WORKLOG.md](docs/WORKLOG.md) · 학습 노트: [docs/learning/](docs/learning/)

## 문제
## 접근
## 기여 (내가 한 것)
## 결과와 한계
## AI 활용 범위와 검증 방법
(각 칸은 결과가 나오는 대로 채운다)

## 빠른 시작
```bash
uv sync --all-extras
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
git pull; uv sync --all-extras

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
