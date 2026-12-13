"""D9 시나리오 보고서 4개 생성. 실행: uv run python scripts/make_scenarios.py [--provider claude-cli]

시나리오는 시드 0 테스트셋(학습에 안 쓴 행)에서 고른다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mqc.copilot import Copilot, RiskModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.llm import get_provider
from mqc.rag.corpus import load_corpus
from mqc.rag.retrieval import BM25, chunk_corpus

OUT = Path("docs/results/d9_scenarios")


def pick(test):
    return {
        "1_과부하_고장": test[(test["osf"] == 1) & (test["twf"] == 0)].iloc[0],
        "2_열방출_고장": test[test["hdf"] == 1].iloc[0],
        "3_공구마모_위험_고장없음": test[
            (test["failure"] == 0) & (test["tool_wear_min"] >= 205)
        ].iloc[0],
        "4_정상": test[(test["failure"] == 0) & (test["tool_wear_min"] < 50)].iloc[0],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default="none")
    p.add_argument("--model")
    args = p.parse_args()

    df = ai4i.load()
    train, test = anomaly.random_split(df, seed=0)
    copilot = Copilot(
        RiskModel(train),
        BM25(chunk_corpus(load_corpus())),
        None if args.provider == "none" else get_provider(args.provider, args.model),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    index = [
        "# D9 시나리오 보고서",
        "",
        f"- LLM: {args.provider}",
        "",
        "| 시나리오 | UDI | 실제 고장 | 위험 점수 | 경보 | 원인 후보 |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in pick(test).items():
        rep = copilot.run(row)
        (OUT / f"{name}.md").write_text(
            rep.to_markdown(f"{name} (UDI {row['udi']})"), encoding="utf-8"
        )
        actual = "+".join(m.upper() for m in ai4i.FAILURE_MODES if row[m] == 1) or "없음"
        cause = ", ".join(f"{f.mode} {f.status}" for f in rep.findings) or "-"
        index.append(
            f"| [{name}]({name}.md) | {row['udi']} | {actual} | {rep.score:.3f} | "
            f"{rep.tier} | {cause} |"
        )
    (OUT / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print("\n".join(index))


if __name__ == "__main__":
    main()
