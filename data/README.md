# 데이터

| 이름 | 용도 | 출처 / 라이선스 | 받는 법 |
|---|---|---|---|
| AI4I 2020 Predictive Maintenance | 공정 데이터 이상(고장) 탐지 | UCI, doi:10.24432/C5HS5C, CC BY 4.0 | `uv run python scripts/download_data.py` |
| SECOM | 범용화: 반도체 공정 불량 탐지 (센서 590개, 1,567행) | UCI, doi:10.24432/C54305, CC BY 4.0 | `uv run python scripts/run_secom.py --download` |
| 제조 문서 코퍼스 (17편, 조항 98개) | RAG 검색·답변 | 이 프로젝트에서 직접 작성한 가상 문서 (회사 기밀 아님). 수치는 AI4I 생성 규칙에 맞춤 | `data/corpus/` |
| RAG 평가 질문셋 (47문항) | RAG 평가 | 직접 작성. 정답 근거 조항 포함, 답 없는 질문 6개 | `data/eval/rag_qa.jsonl` |

원본 파일(`data/raw/`)은 git 에 올리지 않는다.

- 사용 중인 AI4I 파일 sha256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` (맨 앞에 UTF-8 BOM 포함)
- 분석 결과: [docs/DATA_CARD.md](../docs/DATA_CARD.md)
