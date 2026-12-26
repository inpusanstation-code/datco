"""P6: 센서가 조금 틀어지면(드리프트·잡음) 최고 모델은 얼마나 버티나?

실행: uv run python scripts/run_drift.py → runs.jsonl, docs/results/drift.md
학습은 깨끗한 데이터로, 평가 데이터에만 센서 오차를 넣는다 (현장에서 센서 교정이 어긋난 상황).
- 치우침(offset): 값 전체가 한쪽으로 밀림. 예) 온도 센서가 +1 K 높게 읽음
- 잡음(noise): 값마다 무작위로 흔들림. 예) 회전수 ±1% 정도 흔들림
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from mqc.anomaly.baselines import PHYSICS_NUMERIC, GradientBoostingModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/drift.md")
# (이름, 설명, 평가 데이터를 바꾸는 함수)
SCENARIOS = [
    ("clean", "오차 없음", lambda d, r: d),
    (
        "air_temp_plus1k",
        "외기 온도 +1 K 치우침",
        lambda d, r: d.assign(air_temp_k=d.air_temp_k + 1),
    ),
    (
        "process_temp_minus1k",
        "공정 온도 −1 K 치우침",
        lambda d, r: d.assign(process_temp_k=d.process_temp_k - 1),
    ),
    (
        "rpm_noise_1pct",
        "회전수 잡음 ±1%",
        lambda d, r: d.assign(rpm=d.rpm * (1 + r.normal(0, 0.01, len(d)))),
    ),
    ("torque_plus5pct", "토크 +5% 치우침", lambda d, r: d.assign(torque_nm=d.torque_nm * 1.05)),
    (
        "wear_plus10min",
        "공구 마모 +10분 (기록 지연)",
        lambda d, r: d.assign(tool_wear_min=d.tool_wear_min + 10),
    ),
]


def main() -> None:
    df = ai4i.load(RAW)
    scores = {name: [] for name, _, _ in SCENARIOS}
    for s in anomaly.SEEDS:
        train, test = anomaly.random_split(df, s)
        model = GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=s).fit(train)
        y = test["failure"].to_numpy()
        for name, _, shift in SCENARIOS:
            noisy = shift(test.copy(), np.random.default_rng(s))
            scores[name].append(average_precision_score(y, model.score(noisy)))
    clean = float(np.mean(scores["clean"]))
    rows = ["| 센서 오차 | PR-AUC (평균 ± 표준편차) | 오차 없음 대비 |", "|---|---|---|"]
    metrics = {}
    for name, label, _ in SCENARIOS:
        m, sd = float(np.mean(scores[name])), float(np.std(scores[name]))
        metrics[f"pr_auc_{name}"] = round(m, 4)
        rows.append(f"| {label} | {m:.3f} ± {sd:.3f} | {m - clean:+.3f} |")
    worst = min((k for k in metrics if k != "pr_auc_clean"), key=metrics.get)
    Tracker().log(
        Run(
            name="drift_gb_physics",
            hypothesis="온도 1 K 치우침은 HDF 기준(온도차 8.6 K)에 바로 걸려 PR-AUC 를 0.05 이상 떨어뜨리고, "
            "회전수 1% 잡음은 영향이 작다",
            params={
                "model": "gradient_boosting_physics",
                "seeds": list(anomaly.SEEDS),
                "scenarios": [n for n, _, _ in SCENARIOS],
            },
            metrics=metrics,
            status="success",
            conclusion=f"오차 없음 {clean:.3f}, 가장 나쁨 {worst[7:]} {metrics[worst]:.3f}",
        )
    )
    OUT.write_text(
        "# 센서 오차에 대한 견고성 (그래디언트 부스팅 + 물리 변수)\n\n"
        "> 자동 생성: `uv run python scripts/run_drift.py` · 학습은 깨끗한 데이터, "
        "평가 데이터에만 오차 · 시드 5개\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
