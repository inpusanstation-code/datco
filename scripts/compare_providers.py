"""D12: LLM별 RAG 답변 비교표 (품질·속도). eval_rag.py 를 provider 별로 돌린 뒤 실행한다.

실행: uv run python scripts/compare_providers.py → docs/results/provider_comparison.md
runs.jsonl 의 rag_answer_eval 기록 중 provider/model 별 최신 1건(47문항 전부 돈 것)만 쓴다.
"""

from __future__ import annotations

import json
from pathlib import Path

RUNS = Path("experiments/runs.jsonl")
OUT = Path("docs/results/provider_comparison.md")
COLS = [  # (지표, 제목, 높을수록 좋은가)
    ("rule_accuracy_answerable", "정답률(규칙)", True),
    ("abstain_when_unanswerable", "답 없을 때 '모른다'", True),
    ("citation_precision", "인용 정밀도", True),
    ("invalid_citation_rate", "지어낸 인용 비율", False),
    ("judge_accuracy", "정답률(LLM 채점)", True),
    ("latency_s", "평균 응답(초)", False),
]


def latest_full_runs(lines: list[str], n_questions: int = 47) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("name") != "rag_answer_eval" or r.get("metrics", {}).get("n") != n_questions:
            continue
        p = r["params"]
        out[f"{p['provider']}/{p['model']}"] = r
    return out


def table(runs: dict[str, dict]) -> str:
    head = "| provider/model | " + " | ".join(t for _, t, _ in COLS) + " |"
    rows = [head, "|" + "---|" * (len(COLS) + 1)]
    for key, r in sorted(runs.items()):
        m = r["metrics"]
        cells = ["-" if m.get(c) is None else f"{m[c]:.3f}" for c, _, _ in COLS]
        rows.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    runs = latest_full_runs(RUNS.read_text(encoding="utf-8").splitlines())
    if not runs:
        print(
            "아직 47문항 전체를 돈 rag_answer_eval 기록이 없습니다. scripts/eval_rag.py 먼저 실행."
        )
        return
    OUT.write_text(
        "# LLM 비교: RAG 답변 (47문항, BM25 k=5 같은 검색 결과)\n\n"
        "> 자동 생성: `uv run python scripts/compare_providers.py`\n"
        "> 비용: claude-cli 는 구독(호출당 비용 없음, 사용량 제한), 로컬 모델은 전기·GPU, "
        "API 는 토큰 단가. 숫자 대신 이 차이를 함께 본다.\n\n" + table(runs) + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
