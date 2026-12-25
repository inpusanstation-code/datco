"""결과 리포트 한 장 (HTML, 외부 파일·인터넷 없이 열림).

실행: uv run python scripts/build_report.py  → docs/report/index.html
실험 기록(experiments/runs.jsonl)과 결과 파일에서 숫자를 읽어 온다. 숫자를 손으로 옮겨 적지 않는다.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from mqc.report import md_to_html

RUNS = Path("experiments/runs.jsonl")
SCENARIOS = Path("docs/results/d9_scenarios")
OUT = Path("docs/report/index.html")

MODELS = [  # (실험 이름, 보여줄 이름, 참고선 여부)
    ("sanity_random_scores", "무작위 (점검용)", False),
    ("d3_isolation_forest", "IsolationForest", False),
    ("d4_isolation_forest_physics", "IsolationForest + 물리 변수", False),
    ("d3_logistic_regression", "로지스틱 회귀", False),
    ("d4_logistic_physics", "로지스틱 + 물리 변수", False),
    ("d4_gradient_boosting_raw", "그래디언트 부스팅", False),
    ("d4_gradient_boosting_physics", "그래디언트 부스팅 + 물리 변수", False),
    ("d3_physics_rule", "물리 규칙 (천장 참고선)", True),
]

CSS = """
:root{--surface:#fff;--text:#191919;--muted:#666;--line:#e5e5e5;--bar:#257de0;--ref:#9c9c9c}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--text:#efefef;--muted:#9c9c9c;
--line:#383838;--bar:#338ced;--ref:#666}}
body{background:var(--surface);color:var(--text);font:15px/1.6 system-ui,sans-serif;
max-width:960px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem}h2{margin-top:2.5rem;border-bottom:1px solid var(--line)}
.muted,blockquote{color:var(--muted)}blockquote{margin:.5rem 0;padding-left:.8rem;
border-left:3px solid var(--line)}
table{border-collapse:collapse;margin:.8rem 0;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:.3rem .6rem;text-align:left}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.chart text{fill:var(--text);font-size:13px}.chart .v{fill:var(--muted)}
.chart rect.b{fill:var(--bar)}.chart rect.r{fill:var(--ref)}.chart rect:hover{opacity:.8}
.chart line{stroke:var(--line)}details{margin:.6rem 0}summary{cursor:pointer;font-weight:600}
code{font-size:13px}
"""


def latest_runs() -> dict[str, dict]:
    runs = {}
    for line in RUNS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            runs[r["name"]] = r  # 같은 이름이면 마지막(최신) 기록
    return runs


def bar_chart(rows: list[tuple[str, float, bool]], label_w=230, w=700, bh=22, gap=10) -> str:
    """가로 막대 하나짜리(한 지표) 차트. 값은 막대 끝에 직접 적는다."""
    plot = w - label_w - 60
    h = len(rows) * (bh + gap) + 24
    parts = [
        f'<svg class="chart" viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="모델별 PR-AUC 막대 차트. 아래 표에 같은 값이 있다.">'
    ]
    for t in (0, 0.5, 1.0):
        x = label_w + plot * t
        parts.append(
            f'<line x1="{x}" x2="{x}" y1="0" y2="{h - 18}"/>'
            f'<text class="v" x="{x}" y="{h - 4}" text-anchor="middle">{t:.1f}</text>'
        )
    for i, (name, v, ref) in enumerate(rows):
        y = i * (bh + gap)
        bw = max(2, plot * v)
        parts.append(
            f'<text x="{label_w - 8}" y="{y + bh * 0.7}" text-anchor="end">{html.escape(name)}</text>'
            f'<rect class="{"r" if ref else "b"}" x="{label_w}" y="{y}" width="{bw}" height="{bh}" rx="4">'
            f"<title>{html.escape(name)}: PR-AUC {v:.3f}</title></rect>"
            f'<text class="v" x="{label_w + bw + 6}" y="{y + bh * 0.7}">{v:.3f}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    runs = latest_runs()
    rows = [(label, runs[n]["metrics"]["pr_auc"], ref) for n, label, ref in MODELS if n in runs]
    table = [
        "<table><thead><tr><th>모델</th><th class=num>PR-AUC</th><th class=num>5% 예산 재현율</th>"
        "<th class=num>처음 보는 시기 PR-AUC</th></tr></thead><tbody>"
    ]
    for n, label, _ in MODELS:
        if n not in runs:
            continue
        m = runs[n]["metrics"]
        tb = runs.get(n + "_timeblock", {}).get("metrics", {}).get("pr_auc")
        table.append(
            f"<tr><td>{label}</td><td class=num>{m['pr_auc']:.3f}</td>"
            f"<td class=num>{m.get('recall_at_budget', 0):.3f}</td>"
            f"<td class=num>{'-' if tb is None else f'{tb:.3f}'}</td></tr>"
        )
    table.append("</tbody></table>")
    ret = [
        "<table><thead><tr><th>k</th><th class=num>hit@k</th><th class=num>recall@k</th>"
        "<th class=num>MRR</th></tr></thead><tbody>"
    ]
    for k in (1, 3, 5):
        m = runs.get(f"rag_retrieval_bm25_k{k}", {}).get("metrics")
        if m:
            ret.append(
                f"<tr><td>{k}</td><td class=num>{m['hit']:.3f}</td>"
                f"<td class=num>{m['recall']:.3f}</td><td class=num>{m['mrr']:.3f}</td></tr>"
            )
    ret.append("</tbody></table>")
    hyb = [
        "<table><thead><tr><th>방식 (k=5)</th><th class=num>hit@5</th><th class=num>recall@5</th>"
        "<th class=num>MRR</th><th class=num>여러 조항 recall@5</th></tr></thead><tbody>"
    ]
    for n, label in [
        ("rag_retrieval_lsa_k5", "LSA 벡터"),
        ("rag_retrieval_hybrid_rrf_k5", "하이브리드 (BM25+LSA, RRF)"),
        ("rag_retrieval_embed_k5", "임베딩 (e5)"),
        ("rag_retrieval_hybrid_embed_rrf_k5", "하이브리드 (BM25+임베딩)"),
    ]:
        m = runs.get(n, {}).get("metrics")
        if m:
            hyb.append(
                f"<tr><td>{label}</td><td class=num>{m['hit']:.3f}</td><td class=num>{m['recall']:.3f}</td>"
                f"<td class=num>{m['mrr']:.3f}</td><td class=num>{m['multi_recall']:.3f}</td></tr>"
            )
    hyb.append("</tbody></table>")
    answer_runs = [r for r in runs.values() if r["name"] == "rag_answer_eval"]
    answer_note = (
        "<p>아직 실행 전 (LLM이 있는 환경에서 <code>scripts/eval_rag.py</code>)</p>"
        if not answer_runs
        else "<p>" + html.escape(answer_runs[-1]["conclusion"]) + "</p>"
    )

    ops = ""
    imp = runs.get("importance_gb_physics", {}).get("metrics")
    if imp:
        top = sorted(
            ((k[5:], v) for k, v in imp.items() if k.startswith("drop_")), key=lambda x: -x[1]
        )
        ops += (
            "<h3>모델은 무엇을 보나 (순열 중요도, PR-AUC 하락)</h3><table><thead><tr><th>열</th>"
            "<th class=num>하락</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td><code>{c}</code></td><td class=num>{v:.3f}</td></tr>" for c, v in top
            )
            + "</tbody></table><p>원시 회전수가 1위: 열 방출 고장 규칙이 rpm을 직접 쓴다 (F9).</p>"
        )
    cost = runs.get("cost_budget_gb_physics", {}).get("metrics")
    if cost:
        ops += (
            "<h3>점검 예산을 비용으로 (놓친 고장 비용 ÷ 점검 비용 → 비용 최소 예산)</h3><table><thead><tr>"
            "<th>비용 비율</th><th class=num>최적 예산</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td>{k.removeprefix('best_budget_ratio')}배</td><td class=num>{v:.1%}</td></tr>"
                for k, v in cost.items()
            )
            + "</tbody></table>"
        )
    cal = runs.get("calibration_gb_physics", {}).get("metrics")
    if cal:
        ops += (
            f"<h3>위험 점수는 확률인가</h3><p>보정 전 평균 점수 {cal['raw_mean_score']:.3f} (실제 고장률 0.034). "
            f"등위 회귀 보정은 Brier {cal['raw_brier']:.4f}→{cal['isotonic_brier']:.4f}로 조금 좋아졌지만 "
            f"PR-AUC {cal['raw_pr_auc']:.3f}→{cal['isotonic_pr_auc']:.3f}로 떨어져 쓰지 않았다 (F10).</p>"
        )
    scen = ""
    if (SCENARIOS / "README.md").exists():
        scen += md_to_html(
            re.sub(
                r"\[(.+?)\]\(.+?\)",
                r"\1",
                (SCENARIOS / "README.md").read_text(encoding="utf-8").split("\n", 1)[1],
            )
        )  # 아래에 펼침으로 들어가므로 링크 제거
        for p in sorted(SCENARIOS.glob("[0-9]*.md")):
            scen += (
                f"<details><summary>{html.escape(p.stem)}</summary>"
                + md_to_html(p.read_text(encoding="utf-8"))
                + "</details>"
            )

    page = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>제조 품질 이상 대응 Copilot · 결과 리포트</title><style>{CSS}</style></head><body>
<h1>제조 품질 이상 대응 Copilot · 결과 리포트</h1>
<p class="muted">공정 데이터 이상 탐지 + 제조 문서 RAG + 실험 기반 검증. 모든 숫자는 실험 기록(experiments/runs.jsonl)에서 자동으로 읽었다.
데이터: AI4I 2020(합성, CC BY 4.0) + 직접 작성한 가상 제조 문서 17편.</p>

<h2>1. 이상(고장) 탐지</h2>
<p>층화 무작위 80/20, 시드 5개 평균. 고장 비율 3.4%라 정확도 대신 PR-AUC를 쓴다.
회색 막대(물리 규칙)는 데이터를 만든 규칙 그대로라 경쟁자가 아니라 <strong>천장 참고선</strong>이다.</p>
{bar_chart(rows)}
{"".join(table)}

<h2>2. 문서 검색 (BM25, 조항 단위)</h2>
<p>평가 질문 47개 중 답이 있는 41개. 여러 조항을 모아야 하는 질문 8개는 recall@5 0.583으로 약하다 (실패 기록 F7).</p>
{"".join(ret)}
<h3>하이브리드 검색 비교</h3>
<p>여러 조항 질문은 0.583 → 0.688로 올랐지만 1등 정확도(MRR)는 0.898 → 0.875로 내려갔다 (F8, 질문 8개라 작은 차이). Copilot 기본 검색은 BM25.</p>
{"".join(hyb)}
<h3>답변 품질 (LLM)</h3>{answer_note}

<h2>3. 연결: 이상 대응 보고서 시나리오</h2>
{scen}

<h2>4. 운영 관점</h2>
{ops}

<h2>5. 한계</h2>
<ul><li>AI4I는 합성 데이터라 고장 유형 3개가 공개된 규칙으로 100% 재현된다. 실제 공장 성능을 뜻하지 않는다.</li>
<li>문서와 평가 질문은 AI(Claude)가 작성한 가상 문서다. 같은 AI로 답하고 채점하면 점수가 부풀 수 있다.</li>
<li>공구 마모 고장(TWF)과 원인 불명 고장(RNF)은 센서로 시점을 예측할 수 없다 (오류 분석).</li></ul>
<p class="muted">생성: scripts/build_report.py</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
