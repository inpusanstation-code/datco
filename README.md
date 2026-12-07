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

# LLM 선택: claude(기본) | local | fake
# Claude 자격 증명: 키를 명령어나 파일에 직접 쓰지 않는다 (셸 기록·git 에 남을 수 있음)
ant auth login                                  # 권장: 브라우저 로그인, 키 없음
# 또는 키를 화면·기록에 남기지 않고 이 터미널에만 넣기:
#   read -rs ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
uv run mqc ask "밀링 공구 마모 고장이란?"

MQC_LLM_PROVIDER=local MQC_LLM_MODEL=qwen3-8b MQC_LOCAL_URL=http://localhost:8080/v1 \
  uv run mqc ask "밀링 공구 마모 고장이란?"
```

## 데이터
[data/README.md](data/README.md) 참고. 공개 데이터와 직접 작성한 가상 문서만 사용한다.
