# 작업 일지

작업한 날마다: **무엇을 / 왜 / 확인 방법**. 실패도 적는다.

---

## 2026-12-07 (월) · D1 · 기획 + 뼈대

### 무엇을
1. 닷코 공고 분석 → 기획안(`docs/PLAN.md`) 작성: 아키텍처, 평가 계획, 12/21까지 일별 로드맵, 범위 줄이는 순서.
2. 레포 뼈대: uv 프로젝트, ruff(코드 검사기), pytest, GitHub Actions CI.
3. LLM provider 인터페이스 (`src/mqc/llm/`): Claude(기본) / 로컬 OpenAI 호환 서버 / Fake(테스트용). 환경 변수 `MQC_LLM_PROVIDER` 로 교체.
4. AI4I 데이터 로더 + 검증 (`src/mqc/data/ai4i.py`): 열 확인, 빈칸, 물리적으로 말이 안 되는 행(공정 온도 < 공기 온도), 라벨 특이점 집계.
5. 실험 기록기 (`src/mqc/tracking/`): 실험 1회 = JSONL 한 줄. 가설·설정·지표·데이터 해시·git 커밋·성공/실패·결론.

### 왜
- 공고가 "근거·데이터·실험으로 검증", "실패 원인 기록"을 요구 → 모델보다 **기록 장치를 먼저** 만들었다. 나중에 만들면 초반 실험이 기록에서 빠진다.
- provider 인터페이스를 먼저 만든 이유: RAG·채점기 등 LLM 쓰는 코드가 늘기 전에 "꽂는 규격"을 정해야 Claude ↔ 로컬 모델 비교(D12)가 코드 수정 없이 된다.
- 데이터 검증을 로더에 넣은 이유: 데이터가 잘못 들어오면 그 뒤 모든 숫자가 틀린다.

### 확인 방법
```bash
uv sync --all-extras
uv run pytest -q        # 11 passed
uv run ruff check .     # All checks passed
MQC_LLM_PROVIDER=fake uv run mqc ask "안녕"   # 네트워크 없이 동작 확인
```
- Claude/로컬 provider 는 가짜 클라이언트로 "요청을 올바르게 만들고, 응답에서 글자만 꺼내는지" 테스트했다. **실제 API 호출은 아직 안 해 봤다** (개발 환경에 API 키 없음) → Dan이 직접 확인 필요.

### 막힌 것 / 실패
- 개발 환경(클라우드)에서 UCI 사이트(archive.ics.uci.edu) 접속이 차단됨. GitHub에 올라온 사본들을 찾아봤지만 대부분 잘리거나 가공된 버전이라 쓰지 않기로 함 (원본이 아닌 데이터로 실험하면 결과를 믿을 수 없음). → Dan이 원본을 받아 전달하기로.

---

## 2026-12-07 (월) · D2 · AI4I 데이터 분석 + 평가 규칙 확정 (하루 앞당김)

### 무엇을
1. Dan이 전달한 원본 `ai4i2020.csv` 검증: 10,000행, 고장 339건(3.4%), sha256 `dc6630cd…a8e`. 데이터 검사기 통과.
2. 탐색 분석 스크립트(`scripts/eda_ai4i.py`) → 데이터 카드(`docs/DATA_CARD.md`) 자동 생성.
3. 물리 파생 변수 3개: 온도차, 동력(W), 마모×토크.
4. 평가 규칙 코드(`src/mqc/eval/anomaly.py`): 층화 무작위 80/20 × 시드 5개, 시간 구간 보조 분할, PR-AUC, 점검 예산 5% 재현율, 유형별 재현율.
5. 평가 도구 점검 실험 1회 기록 (무작위 점수).

### 왜
- **평가 규칙을 모델보다 먼저 고정**: 결과를 보고 유리한 평가 방식을 고르는 걸 막기 위해.
- 정확도 대신 PR-AUC: 고장이 3.4%뿐이라 "전부 정상"이라고만 해도 정확도 96.6%.
- "점검 예산 5% 재현율"을 추가한 이유: 현장 담당자가 이해하는 말("하루 500대 중 25대만 볼 수 있을 때 고장을 몇 % 미리 잡나")로 바꾼 지표.

### 중요한 발견 (면접 포인트)
- **HDF/PWF/OSF 라벨은 논문에 공개된 규칙으로 100% 재현된다** (287/287, 오경보 0). 즉 이 데이터는 시뮬레이터 출력이다. ML 점수가 높아도 "시뮬레이터 규칙을 다시 찾았을 뿐"일 수 있다 → D3에서 물리 규칙 기준선을 꼭 같이 비교하고, 한계에 명시.
- **UDI는 사실상 시간 순서**이고 HDF 108/115건이 UDI 4001~5000에 몰려 있다 → UDI·제품 번호를 입력에서 빼기로 결정 (넣으면 "그 시기"를 외워서 맞히는 꼼수).
- TWF는 마모 200~240분에서 급증하지만 그 구간에서도 대부분 고장이 안 남 → 위험 점수로 다룬다.

### 확인 방법
```bash
uv run pytest -q                     # 18 passed
uv run python scripts/eda_ai4i.py    # DATA_CARD.md 재생성 + 점검 실험 기록
tail -1 experiments/runs.jsonl       # 무작위 점수 PR-AUC 0.036 ≈ 고장 비율 0.034 → 평가 도구 정상
```

### 막힌 것 / 실패
- 작업 폴더를 옮겼더니 가상환경(.venv)이 옛 경로를 가리켜 `import mqc` 실패. `.venv` 삭제 후 `uv sync`로 해결. (교훈: uv 가상환경은 경로에 묶여 있다)
- 받은 CSV 맨 앞에 BOM(보이지 않는 표시 문자)이 있었음 → 로더에 `encoding="utf-8-sig"` 명시.

---

## 2026-12-07 (월) · 추가 · LLM provider 4종 추가 (Dan 요청)

### 무엇을
- `claude-cli`: 로컬 Claude Code CLI 를 `claude -p --output-format json` 으로 불러 **구독으로, API 키 없이** 사용. 도구 전부 끔, 세션 기록 안 남김, 빈 임시 폴더에서 실행, 환경의 `ANTHROPIC_API_KEY` 는 빼고 실행.
- `gemini`: Gemini 의 OpenAI 호환 주소를 써서 기존 `OpenAICompatProvider` 를 재사용. 키는 `GEMINI_API_KEY` 환경 변수에서만.
- `ollama`, `llamacpp`: 기본 주소(11434, 8080)가 잡힌 프리셋. `MQC_LOCAL_URL` 로 덮어쓰기 가능.
- README 키 입력법을 `read -rs` / `ant auth login` 으로 변경 (명령어에 키를 쓰면 셸 기록에 남음).

### 왜
- Dan이 API 키 없이 먼저 돌려 보고 싶어 함 → 구독 CLI 경로. 다만 사용량 제한 때문에 대량 평가용은 아님 (README 에 명시).
- D1에 만든 provider 인터페이스 덕분에 **나머지 코드는 한 줄도 안 바뀌었다**. Gemini 는 파일 1개(약 40줄), Ollama/llama.cpp 는 설정 몇 줄.

### 확인 방법
```bash
uv run pytest -q    # 24 passed (가짜 서버/가짜 CLI 로 요청 형식 검사)
```
- 실제 호출(구독 CLI, Gemini, Ollama, llama.cpp)은 Dan 컴퓨터에서 확인 필요. 개발 환경에는 키·로컬 서버가 없다.

---

## 2026-12-07 (월) · 추가 · Windows 에서 claude-cli 실패 수정

### 무엇을
- 증상: Dan의 Windows(PowerShell 5)에서 `FileNotFoundError: [WinError 2]`.
- 원인: npm 으로 설치한 claude 는 `claude.cmd` 다. Python subprocess 에 `"claude"` 만 주면 Windows 는 `.cmd` 를 붙여 찾지 않는다. 게다가 같은 폴더에 확장자 없는 `claude`(셸 스크립트)도 있어서 그걸 잡으면 또 실패한다.
- 수정: `resolve_binary()` 가 Windows 에서 `.exe → .cmd → .bat` 순으로 전체 경로를 찾음. `MQC_CLAUDE_BIN` 으로 직접 지정 가능. 못 찾으면 해결법을 알려 주는 오류.
- 함께 고친 것: 출력 인코딩 UTF-8 고정(cp949 로 읽으면 한국어 깨짐), 시스템 프롬프트를 인자 대신 임시 파일로 전달(.cmd 는 cmd.exe 를 거쳐 `& | "` 가 명령을 깨뜨릴 수 있음), `mqc ask` 오류를 긴 traceback 대신 한 줄로.
- README 에 PowerShell 명령 추가 (`&&`, `VAR=값 명령` 은 PowerShell 5 에서 안 됨).

### 왜
- 개발 환경(리눅스)과 Dan 환경(Windows)이 달라서 생긴 문제. 테스트가 리눅스에서만 돌아 못 잡았다.

### 확인 방법
- `uv run pytest -q` → 27 passed. Dan 실제 폴더 구조(`claude` + `claude.cmd`)를 흉내 낸 테스트 추가.
- Dan PC 에서 `uv run mqc ask "안녕"` 재확인 필요.

### 실패 / 교훈
- 이 수정 중간 커밋 하나(e4902d0)는 테스트 1개가 실패한 상태로 푸시됐다. 다음부터 커밋 전에 pytest 를 반드시 돌린다.
- CI 에 windows-latest 를 추가해 같은 종류의 문제를 미리 잡게 했다.
- ✅ 확인 완료 (12/7 15:42 KST): Dan PC(Windows, PowerShell 5)에서 `claude-cli` 실제 호출 성공.
  `[claude-cli/claude-opus-5-5] in=2 out=23 2.11s stop=end_turn` → 구독 경로가 실제로 동작함을 검증.

---

## 2026-12-08 (화) · D3 · 이상 탐지 기준선 3종

### 무엇을
1. `src/mqc/anomaly/baselines.py`: 모두 `fit(train) → score(test)` 모양인 기준선 3개.
   - **물리 규칙**: 논문에 공개된 HDF/PWF/OSF 규칙 + 공구 마모 순 정렬. 학습 없음.
   - **IsolationForest**: 라벨 없이 "평소와 다른 점" 찾기 (비지도).
   - **로지스틱 회귀**: 라벨로 고장 확률 학습 (지도). 원시 센서 5개 + 등급만.
2. `scripts/run_baselines.py`: 시드 5개 × 3모델 + 시간 구간 보조 평가 → 실험 6건 기록, [결과표](../docs/results/d3_baselines.md) 자동 생성.
3. 실험 기록기 버그(F3) 수정.

### 결과 (층화 무작위 80/20, 시드 5개)
| 모델 | PR-AUC | 5% 예산 재현율 | 가장 약한 유형 |
|---|---|---|---|
| 무작위 (D2) | 0.036 | 0.047 | - |
| IsolationForest | 0.086 ± 0.009 | 0.162 | HDF 0.06 |
| 로지스틱 회귀 | 0.440 ± 0.041 | 0.562 | TWF 0.18, HDF 0.45 |
| 물리 규칙 (참고선) | 0.928 ± 0.010 | 0.903 | TWF 0.49 |

### 해석
- **물리 규칙은 공정한 경쟁자가 아니다**: 데이터를 만든 시뮬레이터 규칙과 같기 때문. "규칙을 알면 여기까지 된다"는 천장 참고선. 그래도 TWF는 절반만 잡는다 → TWF는 규칙으로도 못 잡는 무작위성이 있다.
- **로지스틱 0.44 vs 규칙 0.93의 차이**가 D4의 목표다: 도메인 지식(파생 변수)을 넣어 이 간격을 얼마나 줄이나.
- **비지도는 약했다 (F1)**: 고장이 '튀는 값'이 아니라 '평범한 값들의 조합'이라서.
- **시간 구간 평가에서 로지스틱의 HDF 재현율 0.45 → 0.12 (F2)**: 무작위 분할만 봤으면 몰랐을 약점.
- 시간 구간 평가의 "5% 예산 재현율"은 최대치가 0.373이다 (테스트 1000건 중 고장 134건인데 경보는 50개). 그래서 이 표에서는 PR-AUC로 비교해야 한다.

### 가설 맞았나
- 물리 규칙: ✅ HDF/PWF/OSF 전부, TWF 일부
- IsolationForest: ✅ 무작위보다 낫고 지도학습보다 낮음 (생각보다 훨씬 낮음)
- 로지스틱: ✅ PR-AUC 0.3 이상 / ❌ "PWF를 못 잡는다"는 틀림 (F4)

### 확인 방법
```bash
uv run pytest -q                       # 32 passed
uv run python scripts/run_baselines.py # 결과표 재생성 (시드 고정이라 같은 숫자)
```
