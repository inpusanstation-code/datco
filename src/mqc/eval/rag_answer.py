"""RAG 답변 채점.

두 가지 채점을 함께 쓴다.
1. 규칙 채점 (공짜, 빠름, 항상 같은 결과):
   핵심어가 들어 있나, 인용이 정답 조항인가, 모를 때 모른다고 했나
2. LLM 채점 (유연함, 비용 듦, 틀릴 수 있음): 뜻이 맞나, 근거에 충실한가
LLM 채점기는 사람 채점과 비교해서 믿을 만한지 먼저 잰다(compare_with_human).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from mqc.llm import LLMProvider, LLMRequest, Message
from mqc.rag.answer import RagAnswer
from mqc.rag.corpus import Section
from mqc.rag.qa import QAItem


def _norm(s: str) -> str:
    return s.replace(",", "").replace(" ", "").lower()


@dataclass
class RuleScore:
    correct: (
        bool  # 규칙상 정답 (답 있는 질문: 핵심어 전부 + 모른다고 안 함 / 답 없는 질문: 모른다고 함)
    )
    keyword_recall: float | None
    abstained: bool
    citation_precision: float | None  # 단 인용 중 정답 조항 비율
    citation_recall: float | None  # 정답 조항 중 인용된 비율
    has_citation: bool
    invalid_citations: int  # 검색 결과에 없던 주소를 지어낸 수


def rule_score(item: QAItem, ans: RagAnswer) -> RuleScore:
    cites = set(ans.citations)
    if item.type == "unanswerable":
        return RuleScore(
            correct=ans.abstained,
            keyword_recall=None,
            abstained=ans.abstained,
            citation_precision=None,
            citation_recall=None,
            has_citation=bool(cites),
            invalid_citations=len(ans.invalid_citations),
        )
    text = _norm(ans.text)
    kw = [k for k in item.keywords if _norm(k) in text]
    kr = len(kw) / len(item.keywords) if item.keywords else 1.0
    gold = set(item.gold)
    return RuleScore(
        correct=(kr == 1.0) and not ans.abstained,
        keyword_recall=kr,
        abstained=ans.abstained,
        citation_precision=len(cites & gold) / len(cites) if cites else None,
        citation_recall=len(cites & gold) / len(gold),
        has_citation=bool(cites),
        invalid_citations=len(ans.invalid_citations),
    )


JUDGE_SYSTEM = """너는 제조 문서 질의응답 채점관이다.
아래 기준으로만 판단하고 JSON 한 줄만 출력한다.
- correct: 모델 답이 참고 정답과 뜻이 같은가 (표현이 달라도 핵심 사실·숫자가 같으면 true)
  * 참고 정답이 "답 없음"이면, 모델이 문서에 답이 없다고 말했을 때만 true
- faithful: 모델 답의 모든 주장이 [근거 조항]에 실제로 있는가 (근거에 없는 내용을 보탰으면 false)
출력 형식: {"correct": true, "faithful": true, "reason": "한 문장"}"""


def build_judge_prompt(item: QAItem, ans: RagAnswer, sections: dict[str, Section]) -> str:
    shown = {c: sections[c] for c in ans.retrieved if c in sections}
    ctx = "\n\n".join(f"[{c}]\n{s.text}" for c, s in shown.items()) or "(없음)"
    ref = item.answer or "답 없음 (문서에 근거가 없음)"
    return (
        f"[질문]\n{item.question}\n\n[참고 정답]\n{ref}\n\n"
        f"[근거 조항]\n{ctx}\n\n[모델 답]\n{ans.text}"
    )


@dataclass
class JudgeScore:
    correct: bool | None
    faithful: bool | None
    reason: str
    parse_error: bool = False


def llm_judge(
    item: QAItem, ans: RagAnswer, sections: dict[str, Section], judge: LLMProvider
) -> JudgeScore:
    resp = judge.generate(
        LLMRequest(
            messages=[Message("user", build_judge_prompt(item, ans, sections))],
            system=JUDGE_SYSTEM,
            max_tokens=512,
        )
    )
    m = re.search(r"\{.*\}", resp.text, re.S)
    try:
        data = json.loads(m.group()) if m else None
        return JudgeScore(
            bool(data["correct"]), bool(data["faithful"]), str(data.get("reason", ""))
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        # 채점기가 형식을 어기면 숨기지 않고 '채점 실패'로 센다
        return JudgeScore(None, None, resp.text[:200], parse_error=True)


def summarize(records: list[dict]) -> dict[str, float]:
    """records: 질문별 {"type", "rule"(RuleScore dict), "judge"(dict 또는 None), "latency_s"}"""

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")

    ans = [r for r in records if r["type"] != "unanswerable"]
    una = [r for r in records if r["type"] == "unanswerable"]
    out = {
        "n": len(records),
        "rule_accuracy": mean([r["rule"]["correct"] for r in records]),
        "rule_accuracy_answerable": mean([r["rule"]["correct"] for r in ans]),
        "abstain_when_unanswerable": mean([r["rule"]["abstained"] for r in una]),
        "false_abstain_when_answerable": mean([r["rule"]["abstained"] for r in ans]),
        "keyword_recall": mean([r["rule"]["keyword_recall"] for r in ans]),
        "citation_precision": mean([r["rule"]["citation_precision"] for r in ans]),
        "citation_recall": mean([r["rule"]["citation_recall"] for r in ans]),
        "answers_with_citation": mean([r["rule"]["has_citation"] for r in ans]),
        "invalid_citation_rate": mean([r["rule"]["invalid_citations"] > 0 for r in records]),
        "latency_s": mean([r.get("latency_s") for r in records]),
    }
    judged = [r for r in records if r.get("judge")]
    if judged:
        out["judge_accuracy"] = mean([r["judge"]["correct"] for r in judged])
        out["judge_faithfulness"] = mean([r["judge"]["faithful"] for r in judged])
        out["judge_parse_errors"] = sum(r["judge"]["parse_error"] for r in judged)
    for t in sorted({r["type"] for r in records}):
        out[f"rule_accuracy_{t}"] = mean([r["rule"]["correct"] for r in records if r["type"] == t])
    return out


def compare_with_human(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    """(LLM 채점, 사람 채점) 쌍 → 일치율과 코언 카파(우연히 맞는 것을 뺀 일치도)."""
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else 1.0
    return {"n": n, "agreement": agree, "kappa": kappa}


def as_dict(x) -> dict:
    return asdict(x)
