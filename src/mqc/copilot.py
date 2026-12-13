"""제조 품질 이상 대응 Copilot: 이상 탐지 → 원인 후보 → 문서 근거 → 조치 보고서.

흐름
  1. 위험 점수: 학습된 이상 탐지 모델(D4 최고 모델) → 경보 단계(QS-203 기준)
  2. 원인 후보: 절차서의 물리 기준과 비교해 '위반 / 주의 / 정상'을 사람 말로 설명
  3. 질문 생성: 위반·주의 유형마다 정해진 질문 (LLM 없이, 항상 같은 질문)
  4. 근거 검색 + 답변: RAG (인용 필수, 지어낸 인용 검사)
  5. 보고서: Markdown
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mqc.anomaly.baselines import PHYSICS_NUMERIC, GradientBoostingModel
from mqc.data.ai4i import add_physics_features
from mqc.llm import LLMProvider
from mqc.rag.answer import RagAnswer, RagPipeline
from mqc.rag.retrieval import BM25, Hit

OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}  # SOP-104 2


@dataclass(frozen=True)
class Finding:
    mode: str  # TWF | HDF | PWF | OSF
    status: str  # 위반 | 주의
    evidence: str  # 사람이 읽는 근거 (숫자 포함)
    question: str  # RAG 에 물을 질문


def diagnose(row: pd.Series) -> list[Finding]:
    """절차서 기준과 비교. 기준값은 문서(SOP-101~104)에 적힌 숫자와 같다."""
    r = add_physics_features(row.to_frame().T).iloc[0]
    out: list[Finding] = []
    wear, td, rpm, p = r["tool_wear_min"], r["temp_diff_k"], r["rpm"], r["power_w"]
    strain, limit = r["strain_min_nm"], OSF_LIMIT[r["type"]]

    if wear >= 200:
        out.append(
            Finding(
                "TWF",
                "위반",
                f"공구 마모 {wear:.0f}분 ≥ 계획 교체 기준 200분",
                "공구 마모 시간이 교체 기준을 넘었을 때 어떻게 해야 하나요?",
            )
        )
    elif wear >= 180:
        out.append(
            Finding(
                "TWF",
                "주의",
                f"공구 마모 {wear:.0f}분 (교체 기준 200분에 근접)",
                "공구 마모가 180분 이상인 호기는 어떻게 관리하나요?",
            )
        )
    if td < 8.6 and rpm < 1380:
        out.append(
            Finding(
                "HDF",
                "위반",
                f"온도차 {td:.1f} K < 8.6 K 그리고 회전속도 {rpm:.0f} rpm < 1,380 rpm",
                "열 방출 고장 위험 조건이 감지되면 어떻게 조치하나요?",
            )
        )
    elif td < 9.0 and rpm < 1450:
        out.append(
            Finding(
                "HDF",
                "주의",
                f"온도차 {td:.1f} K, 회전속도 {rpm:.0f} rpm (기준 근접)",
                "열 방출 고장 위험 조건은 무엇이고 냉각 점검은 어떻게 하나요?",
            )
        )
    if p < 3500 or p > 9000:
        side = "저동력" if p < 3500 else "고동력"
        out.append(
            Finding(
                "PWF",
                "위반",
                f"동력 {p:,.0f} W ({side}, 정상 3,500~9,000 W 밖)",
                f"{side} 이상이 생기면 어떻게 조치하나요?",
            )
        )
    elif p < 3850 or p > 8100:
        out.append(
            Finding(
                "PWF",
                "주의",
                f"동력 {p:,.0f} W (정상 범위 경계의 10% 이내)",
                "정상 가공 동력 범위와 이상 시 조치는?",
            )
        )
    ratio = strain / limit
    if ratio > 1:
        out.append(
            Finding(
                "OSF",
                "위반",
                f"과부하 지수 {strain:,.0f} 분·Nm > {r['type']} 등급 한계 {limit:,}",
                "과부하 한계를 넘으면 어떻게 조치하나요?",
            )
        )
    elif ratio >= 0.9:
        out.append(
            Finding(
                "OSF",
                "주의",
                f"과부하 지수 {strain:,.0f} 분·Nm = 한계 {limit:,}의 {ratio:.0%}",
                "과부하 지수가 한계의 90%에 도달하면 어떻게 하나요?",
            )
        )
    return out


class RiskModel:
    """D4 최고 모델(그래디언트 부스팅 + 물리 변수)과 경보 기준선."""

    def __init__(self, train: pd.DataFrame, seed: int = 0) -> None:
        # 학습에 쓴 데이터로 기준선을 정하면 점수가 과하게 자신만만해서(0 아니면 1)
        # 기준이 엉뚱해진다.
        # 그래서 학습 데이터의 20%를 따로 떼어 '기준선 정하기(보정)'에만 쓴다.
        fit_part, calib = train_test_split(
            train, test_size=0.2, random_state=seed, stratify=train["failure"]
        )
        self.model = GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=seed).fit(fit_part)
        s = self.model.score(calib)
        # QS-203: 상위 1% = 적색, 상위 1~5% = 황색.
        self.red, self.yellow = float(np.quantile(s, 0.99)), float(np.quantile(s, 0.95))

    def score(self, row: pd.Series) -> float:
        return float(self.model.score(row.to_frame().T.infer_objects())[0])

    def tier(self, score: float, findings: list[Finding]) -> str:
        """QS-203 3: 적색 = 상위 1% 또는 물리 규칙 위반, 황색 = 상위 1~5%.

        공구 마모 200분 초과는 '언제 날지 모르는' 위험이라 적색이 아니라 황색(당일 교체)으로 둔다.
        '주의'만으로는 단계를 올리지 않는다 (점검 예산 5%를 지키기 위해).
        """
        violated = [f for f in findings if f.status == "위반"]
        if score >= self.red or any(f.mode != "TWF" for f in violated):
            return "적색"
        if score >= self.yellow or violated:
            return "황색"
        return "정상"


@dataclass
class Action:
    finding: Finding
    hits: list[Hit]
    answer: RagAnswer | None  # LLM 없이 돌리면 None → 근거 조항 발췌만 보여 준다


@dataclass
class CopilotReport:
    row: pd.Series
    score: float
    tier: str
    findings: list[Finding]
    actions: list[Action] = field(default_factory=list)

    def to_markdown(self, title: str = "") -> str:
        r = add_physics_features(self.row.to_frame().T).iloc[0]
        lines = [
            f"# 이상 대응 보고서{(' · ' + title) if title else ''}",
            "",
            "> 자동 생성 (mqc copilot). 판단 근거와 인용을 사람이 확인한 뒤 조치할 것.",
            "",
            "## 1. 상태",
            "",
            f"- 제품 등급 {r['type']} / 공구 마모 {r['tool_wear_min']:.0f}분 / "
            f"토크 {r['torque_nm']:.1f} Nm / 회전 {r['rpm']:.0f} rpm",
            f"- 공기 {r['air_temp_k']:.1f} K / 공정 {r['process_temp_k']:.1f} K "
            f"(온도차 {r['temp_diff_k']:.1f} K) / 동력 {r['power_w']:,.0f} W / "
            f"과부하 지수 {r['strain_min_nm']:,.0f} 분·Nm",
            f"- **위험 점수 {self.score:.3f} → 경보 {self.tier}** (QS-203 기준)",
            "",
            "## 2. 원인 후보 (절차서 기준과 비교)",
            "",
        ]
        if not self.findings:
            lines.append("- 기준을 벗어나거나 근접한 항목 없음")
        lines += [f"- **{f.mode} {f.status}**: {f.evidence}" for f in self.findings]
        lines += ["", "## 3. 조치 (문서 근거)", ""]
        if not self.actions:
            lines.append("- 해당 없음 (일상 점검, SOP-105)")
        for a in self.actions:
            lines += [f"### {a.finding.mode}: {a.finding.question}", ""]
            if a.answer is None:
                lines.append("(LLM 없이 실행: 관련 조항 원문 발췌)")
                lines.append("")
                for h in a.hits[:2]:
                    body = h.chunk.text.replace("\n", " ")
                    lines.append(f"> **[{h.chunk.cite}] {h.chunk.section_title}** {body}")
                    lines.append("")
                continue
            ans = a.answer
            lines += [ans.text, "", f"- 찾은 근거: {', '.join(ans.retrieved)}"]
            if ans.invalid_citations:
                bad = ", ".join(ans.invalid_citations)
                lines.append(f"- ⚠️ 검색 결과에 없는 인용(검증 실패): {bad}")
            elif ans.citations:
                lines.append("- ✅ 인용 검증: 모든 인용이 검색된 문서 조항과 일치")
            else:
                lines.append("- ⚠️ 인용 없음: 사람이 원문 확인 필요")
            lines.append("")
        return "\n".join(lines) + "\n"


class Copilot:
    def __init__(
        self, risk: RiskModel, retriever: BM25, llm: LLMProvider | None = None, k: int = 5
    ) -> None:
        self.risk, self.retriever, self.k = risk, retriever, k
        self.rag = RagPipeline(retriever, llm, k=k) if llm else None

    def run(self, row: pd.Series) -> CopilotReport:
        findings = diagnose(row)
        score = self.risk.score(row)
        rep = CopilotReport(row, score, self.risk.tier(score, findings), findings)
        for f in findings:
            hits = self.retriever.search(f.question, self.k)
            ans = self.rag.ask(f.question) if self.rag else None
            rep.actions.append(Action(f, hits, ans))
        return rep
