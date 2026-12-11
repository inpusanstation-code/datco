"""RAG 검색 평가 지표.

- hit@k: 정답 조항 중 하나라도 상위 k 안에 있나 (0 또는 1)
- recall@k: 정답 조항 중 몇 %가 상위 k 안에 있나 (여러 조항 질문에서 중요)
- MRR: 첫 정답 조항이 몇 등에 나왔나의 역수 평균 (1등=1, 2등=0.5, 없으면 0)
답 없는 질문은 정답 조항이 없으므로 검색 평가에서 뺀다.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalScore:
    hit: float
    recall: float
    rr: float


def score_retrieval(gold: list[str], retrieved: list[str], k: int) -> RetrievalScore:
    top = retrieved[:k]
    found = [g for g in gold if g in top]
    ranks = [top.index(g) + 1 for g in found]
    return RetrievalScore(
        hit=float(bool(found)),
        recall=len(found) / len(gold),
        rr=1.0 / min(ranks) if ranks else 0.0,
    )


def mean_scores(scores: list[RetrievalScore]) -> dict[str, float]:
    n = len(scores)
    return {
        "hit": sum(s.hit for s in scores) / n,
        "recall": sum(s.recall for s in scores) / n,
        "mrr": sum(s.rr for s in scores) / n,
    }
