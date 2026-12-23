"""P3: 점검 예산을 '비용'으로 정하기.

실행: uv run python scripts/run_cost.py → runs.jsonl, docs/results/cost_budget.md
최고 모델(그래디언트 부스팅 + 물리 변수) 점수로, 상위 몇 %를 점검할 때 총비용이 가장 작은지 본다.
총비용 = 점검 1건 비용 × 점검 수 + 놓친 고장 1건 비용 × 놓친 수 (점검 1건 비용 = 1 로 둔다)
'놓친 고장이 점검보다 몇 배 비싼가'(비용 비율)는 공장마다 달라서 여러 값으로 본다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mqc.anomaly.baselines import PHYSICS_NUMERIC, GradientBoostingModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/cost_budget.md")
RATIOS = [5, 10, 20, 50, 100]
BUDGETS = np.round(np.arange(0.005, 0.2001, 0.005), 3)


def cost_curve(y: np.ndarray, scores: np.ndarray, ratio: float) -> np.ndarray:
    """예산마다 (점검 수 + ratio × 놓친 수) / 전체 수. 행 하나당 평균 비용."""
    order = np.argsort(-scores, kind="stable")
    caught_cum = np.cumsum(y[order])
    n, pos = len(y), y.sum()
    ks = np.maximum(1, np.round(BUDGETS * n).astype(int))
    return (ks + ratio * (pos - caught_cum[ks - 1])) / n


def main() -> None:
    df = ai4i.load(RAW)
    curves = {r: [] for r in RATIOS}
    for s in anomaly.SEEDS:
        train, test = anomaly.random_split(df, s)
        sc = GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=s).fit(train).score(test)
        y = test["failure"].to_numpy()
        for r in RATIOS:
            curves[r].append(cost_curve(y, sc, r))
    rows = [
        "| 놓친 고장 비용 ÷ 점검 비용 | 비용 최소 예산 | 그때 행당 비용 | 5% 예산일 때 | 점검 안 할 때 |",
        "|---|---|---|---|---|",
    ]
    best = {}
    base_rate = float(df["failure"].mean())
    i5 = int(np.where(BUDGETS == 0.05)[0][0])
    for r in RATIOS:
        mean = np.mean(curves[r], axis=0)
        i = int(np.argmin(mean))
        best[r] = float(BUDGETS[i])
        rows.append(
            f"| {r}배 | {BUDGETS[i]:.1%} | {mean[i]:.3f} | {mean[i5]:.3f} | {r * base_rate:.3f} |"
        )
    Tracker().log(
        Run(
            name="cost_budget_gb_physics",
            hypothesis="놓친 고장이 점검보다 20배 이상 비싸면, 비용 최소 예산은 고장률(3.4%)보다 크다",
            params={
                "model": "gradient_boosting_physics",
                "ratios": RATIOS,
                "seeds": list(anomaly.SEEDS),
            },
            metrics={f"best_budget_ratio{r}": best[r] for r in RATIOS},
            status="success",
            conclusion=", ".join(f"{r}배→{best[r]:.1%}" for r in RATIOS),
        )
    )
    OUT.write_text(
        "# 점검 예산을 비용으로 정하기 (그래디언트 부스팅 + 물리 변수, 시드 5개 평균)\n\n"
        "> 자동 생성: `uv run python scripts/run_cost.py` · 점검 1건 비용 = 1 · "
        "비용은 테스트 행 1개당 평균\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
