"""RAG 평가 질문셋.

한 줄 = 질문 하나. gold 는 정답 근거 조항('SOP-101#4.2'), keywords 는 맞는 답이라면 꼭 들어갈 말.
type: single(조항 하나) | multi(여러 조항 종합) | numeric(계산 필요) | unanswerable(문서에 답 없음)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .corpus import Document, section_index

DEFAULT_QA = Path("data/eval/rag_qa.jsonl")
TYPES = {"single", "multi", "numeric", "unanswerable"}


@dataclass(frozen=True)
class QAItem:
    id: str
    question: str
    answer: str | None
    gold: list[str]
    type: str
    keywords: list[str]


def load_qa(path: Path = DEFAULT_QA) -> list[QAItem]:
    with path.open(encoding="utf-8") as f:
        return [QAItem(**json.loads(line)) for line in f if line.strip()]


def validate_qa(items: list[QAItem], docs: list[Document]) -> list[str]:
    """질문셋 자체의 오류를 찾는다. 평가 도구를 믿으려면 정답지부터 검사해야 한다."""
    index = section_index(docs)
    problems = []
    ids = [q.id for q in items]
    if len(ids) != len(set(ids)):
        problems.append("질문 id 중복")
    for q in items:
        if q.type not in TYPES:
            problems.append(f"{q.id}: 알 수 없는 type {q.type}")
        if q.type == "unanswerable":
            if q.gold or q.answer:
                problems.append(f"{q.id}: 답 없는 질문인데 정답/근거가 있음")
            continue
        if not q.gold or not q.answer:
            problems.append(f"{q.id}: 정답 또는 근거 조항이 없음")
        missing = [g for g in q.gold if g not in index]
        if missing:
            problems.append(f"{q.id}: 없는 조항 {missing}")
        if q.type in {"single", "multi"} and not missing:
            # 계산 문제가 아니면, 정답의 핵심어는 근거 조항 안에 실제로 있어야 한다
            gold_text = " ".join(index[g].text for g in q.gold)
            absent = [k for k in q.keywords if k not in gold_text]
            if absent:
                problems.append(f"{q.id}: 핵심어 {absent} 가 근거 조항에 없음")
    return problems
