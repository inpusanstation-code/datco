"""검색 결과를 보고 LLM 이 인용과 함께 답하게 한다."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mqc.llm import LLMProvider, LLMRequest, LLMResponse, Message

from .retrieval import BM25, Hit

NO_ANSWER = "문서에서 답을 찾을 수 없습니다"
CITE = re.compile(r"\[([A-Z]+-\d+#\d+(?:\.\d+)*)\]")

SYSTEM = f"""너는 제조 현장 문서 도우미다. 아래 규칙을 반드시 지킨다.
1. 주어진 [근거] 조항만 사용한다. 너의 일반 지식으로 내용을 보태지 않는다.
2. 문장마다 근거 조항 주소를 대괄호로 붙인다. 예: 공구는 200분에 교체한다 [SOP-101#4.1]
3. 근거에 답이 없으면 정확히 "{NO_ANSWER}" 라고만 답한다. 추측하지 않는다.
4. 계산이 필요하면 근거의 숫자로 계산 과정을 짧게 보여 준다.
5. 한국어로, 3문장 이내로 답한다."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(
        f"[{h.chunk.cite}] ({h.chunk.doc_title} / {h.chunk.section_title})\n{h.chunk.text}"
        for h in hits
    )
    return f"[근거]\n{ctx or '(검색 결과 없음)'}\n\n[질문]\n{question}"


@dataclass
class RagAnswer:
    question: str
    text: str
    hits: list[Hit]
    citations: list[str]
    abstained: bool  # "모른다"고 답했나
    invalid_citations: list[str] = field(default_factory=list)  # 검색 결과에 없는 주소를 지어냄
    llm: LLMResponse | None = None

    @property
    def retrieved(self) -> list[str]:
        return [h.chunk.cite for h in self.hits]


def check_citations(text: str, retrieved: list[str]) -> tuple[list[str], list[str]]:
    """답에 달린 인용을 뽑고, 검색 결과에 없던 주소(지어낸 인용)를 골라낸다."""
    cites = list(dict.fromkeys(CITE.findall(text)))
    return cites, [c for c in cites if c not in retrieved]


class RagPipeline:
    def __init__(self, retriever: BM25, llm: LLMProvider, k: int = 5) -> None:
        self.retriever, self.llm, self.k = retriever, llm, k

    def ask(self, question: str) -> RagAnswer:
        hits = self.retriever.search(question, self.k)
        resp = self.llm.generate(
            LLMRequest(
                messages=[Message("user", build_prompt(question, hits))],
                system=SYSTEM,
                max_tokens=1024,
            )
        )
        cites, invalid = check_citations(resp.text, [h.chunk.cite for h in hits])
        return RagAnswer(
            question=question,
            text=resp.text.strip(),
            hits=hits,
            citations=cites,
            abstained=NO_ANSWER in resp.text,
            invalid_citations=invalid,
            llm=resp,
        )
