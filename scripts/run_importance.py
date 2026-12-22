"""P2: 최고 모델(그래디언트 부스팅 + 물리 변수)은 무엇을 보고 판단하나? — 순열 중요도.

실행: uv run python scripts/run_importance.py → runs.jsonl, docs/results/importance.md
방법: 평가 데이터에서 열 하나만 무작위로 섞어(다른 행 값과 바꿔) PR-AUC 가 얼마나 떨어지는지 본다.
많이 떨어질수록 모델이 그 열에 기대고 있다. 시드 5개 × 섞기 5번 평균.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from mqc.anomaly.baselines import CATEGORICAL, PHYSICS_NUMERIC, GradientBoostingModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/importance.md")
REPEATS = 5
FEATURES = PHYSICS_NUMERIC + CATEGORICAL


def importance_one_split(df, seed):
    train, test = anomaly.random_split(df, seed)
    model = GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=seed).fit(train)
    x = ai4i.add_physics_features(test)
    y = test["failure"].to_numpy()
    base = average_precision_score(y, model.pipe.predict_proba(x)[:, 1])
    rng = np.random.default_rng(seed)
    drops = {}
    for col in FEATURES:
        ds = []
        for _ in range(REPEATS):
            xp = x.copy()
            xp[col] = rng.permutation(xp[col].to_numpy())
            ds.append(base - average_precision_score(y, model.pipe.predict_proba(xp)[:, 1]))
        drops[col] = float(np.mean(ds))
    return base, drops


def main() -> None:
    df = ai4i.load(RAW)
    bases, all_drops = [], {c: [] for c in FEATURES}
    for s in anomaly.SEEDS:
        base, drops = importance_one_split(df, s)
        bases.append(base)
        for c, d in drops.items():
            all_drops[c].append(d)
    mean = {c: float(np.mean(v)) for c, v in all_drops.items()}
    std = {c: float(np.std(v)) for c, v in all_drops.items()}
    order = sorted(FEATURES, key=lambda c: -mean[c])
    Tracker().log(
        Run(
            name="importance_gb_physics",
            hypothesis="물리 변수(동력·온도차·마모×토크)가 원시 센서보다 중요도가 높다 "
            "(데이터 생성 규칙이 바로 이 조합이므로)",
            params={
                "model": "gradient_boosting_physics",
                "seeds": list(anomaly.SEEDS),
                "repeats": REPEATS,
                "metric": "pr_auc_drop",
            },
            metrics={f"drop_{c}": round(mean[c], 4) for c in FEATURES}
            | {"base_pr_auc": round(float(np.mean(bases)), 4)},
            status="success",
            conclusion="중요도 순: " + " > ".join(order[:4]),
        )
    )
    rows = ["| 순위 | 열 | PR-AUC 하락 (평균 ± 표준편차) |", "|---|---|---|"]
    rows += [f"| {i} | `{c}` | {mean[c]:.3f} ± {std[c]:.3f} |" for i, c in enumerate(order, 1)]
    OUT.write_text(
        "# 순열 중요도: 그래디언트 부스팅 + 물리 변수\n\n"
        f"> 자동 생성: `uv run python scripts/run_importance.py` · 기준 PR-AUC {np.mean(bases):.3f} "
        f"(시드 5개 평균) · 열마다 5번 섞기\n\n" + "\n".join(rows) + "\n\n"
        "주의: 서로 연결된 열(예: torque_nm 과 power_w)은 하나를 섞어도 다른 열이 정보를 대신 줘서 "
        "중요도가 낮게 나올 수 있다.\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
