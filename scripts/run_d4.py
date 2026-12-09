"""D4: 개선 실험 (물리 파생 변수, 트리 모델) + 점검 예산별 재현율 + 오류 분석.

실행: uv run python scripts/run_d4.py
결과: experiments/runs.jsonl, docs/results/d4_improvements.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mqc.anomaly.baselines import (
    PHYSICS_NUMERIC,
    RAW_NUMERIC,
    GradientBoostingModel,
    IsolationForestModel,
    LogisticModel,
    PhysicsRuleModel,
)
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.report import md_table
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/d4_improvements.md")
TIME_BLOCK = (4000, 5000)

# (이름, 만드는 함수, 가설)
EXPERIMENTS = [
    (
        "logistic_physics",
        lambda s: LogisticModel(numeric=PHYSICS_NUMERIC, seed=s),
        "물리 변수 3개를 넣으면 로지스틱 PR-AUC 가 0.44 에서 크게 오르고(>0.6), 특히 OSF·HDF 가 좋아진다",
    ),
    (
        "isolation_forest_physics",
        lambda s: IsolationForestModel(seed=s, numeric=PHYSICS_NUMERIC),
        "물리 변수를 넣으면 고장이 '튀는 점'이 되어 비지도도 0.086 보다 오른다 (F1 후속)",
    ),
    (
        "gradient_boosting_raw",
        lambda s: GradientBoostingModel(numeric=RAW_NUMERIC, seed=s),
        "트리는 조건의 조합을 표현할 수 있어 원시 센서만으로도 로지스틱(0.44)보다 훨씬 높다",
    ),
    (
        "gradient_boosting_physics",
        lambda s: GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=s),
        "트리 + 물리 변수가 가장 높고, 물리 규칙 천장(0.93)에 근접한다",
    ),
]
D3_REF = {  # D3 결과 (docs/results/d3_baselines.md)
    "logistic_regression (D3)": 0.440,
    "isolation_forest (D3)": 0.086,
    "physics_rule (천장 참고선)": 0.928,
}
BUDGETS = [0.01, 0.02, 0.034, 0.05, 0.10]


def fmt(ms: tuple[float, float]) -> str:
    m, s = ms
    return "-" if np.isnan(m) else f"{m:.3f} ± {s:.3f}"


def main() -> None:
    df = ai4i.load(RAW)
    digest = ai4i.sha256(RAW)
    tracker = Tracker()
    summary, time_rows = {}, []

    for name, make, hyp in EXPERIMENTS:
        results = [
            anomaly.evaluate(test, make(seed).fit(train).score(test))
            for seed in anomaly.SEEDS
            for train, test in [anomaly.random_split(df, seed)]
        ]
        s = anomaly.summarize(results)
        summary[name] = s
        tracker.log(
            Run(
                name=f"d4_{name}",
                hypothesis=hyp,
                params={"model": name, "seeds": list(anomaly.SEEDS)},
                metrics={k: round(v[0], 4) for k, v in s.items() if not np.isnan(v[0])},
                data={"sha256": digest, "split": "stratified_random_80_20"},
                status="success",
                conclusion=f"PR-AUC {fmt(s['pr_auc'])}, 5% 예산 재현율 {fmt(s['recall_at_budget'])}",
            )
        )
        train, test = anomaly.time_block_split(df, *TIME_BLOCK)
        m = anomaly.evaluate(test, make(0).fit(train).score(test))
        time_rows.append((name, m))
        tracker.log(
            Run(
                name=f"d4_{name}_timeblock",
                hypothesis="물리 변수가 있으면 처음 보는 시기의 HDF 도 잡는다 (F2 후속)",
                params={"model": name, "test_udi": list(TIME_BLOCK)},
                metrics={k: round(v, 4) for k, v in m.flat().items() if not np.isnan(v)},
                data={"sha256": digest, "split": f"time_block_{TIME_BLOCK[0]}_{TIME_BLOCK[1]}"},
                status="success",
                conclusion=f"PR-AUC {m.pr_auc:.3f}, HDF 재현율 {m.mode_recall_at_budget['hdf']:.2f}",
            )
        )

    best = max(summary, key=lambda k: summary[k]["pr_auc"][0])
    make_best = dict((n, f) for n, f, _ in EXPERIMENTS)[best]

    # 점검 예산(임계값)별 재현율: 최고 모델 vs 물리 규칙, 시드 5개 평균
    budget_rows = []
    for b in BUDGETS:
        rec_m, rec_r = [], []
        for seed in anomaly.SEEDS:
            train, test = anomaly.random_split(df, seed)
            rec_m.append(
                anomaly.evaluate(test, make_best(seed).fit(train).score(test), b).recall_at_budget
            )
            rec_r.append(anomaly.evaluate(test, PhysicsRuleModel().score(test), b).recall_at_budget)
        budget_rows.append((b, np.mean(rec_m), np.mean(rec_r)))

    # 오류 분석: 시드 0, 5% 예산에서 최고 모델이 놓친 고장과 잘못 울린 경보
    train, test = anomaly.random_split(df, 0)
    scores = make_best(0).fit(train).score(test)
    k = int(round(anomaly.ALERT_BUDGET * len(test)))
    t = ai4i.add_physics_features(test).assign(score=scores)
    t["alert"] = False
    t.iloc[np.argsort(-scores, kind="stable")[:k], t.columns.get_loc("alert")] = True
    missed = t[(t["failure"] == 1) & ~t["alert"]]
    false_alarm = t[(t["failure"] == 0) & t["alert"]]

    def mode_of(r: pd.Series) -> str:
        ms = [m.upper() for m in ai4i.FAILURE_MODES if r[m] == 1]
        return "+".join(ms) if ms else "유형없음"

    missed_tbl = (
        missed.assign(유형=missed.apply(mode_of, axis=1))[
            [
                "유형",
                "type",
                "tool_wear_min",
                "torque_nm",
                "rpm",
                "temp_diff_k",
                "power_w",
                "strain_min_nm",
                "score",
            ]
        ]
        .round(2)
        .sort_values("유형")
    )
    fa = false_alarm[
        ["tool_wear_min", "torque_nm", "rpm", "temp_diff_k", "power_w", "strain_min_nm"]
    ]
    fa_vs = pd.DataFrame(
        {
            "잘못 울린 경보 중앙값": fa.median(),
            "전체 정상 중앙값": t.loc[t["failure"] == 0, fa.columns].median(),
        }
    ).round(1)

    for frame in (missed_tbl, fa_vs):
        frame.columns = [str(c) for c in frame.columns]
    lines = [
        "# D4 결과: 개선 실험 + 오류 분석",
        "",
        "> 자동 생성: `uv run python scripts/run_d4.py` · 해석은 작업 일지/학습 노트 04",
        "",
        "## 기본 평가 (층화 무작위 80/20, 시드 5개)",
        "",
        "| 모델 | PR-AUC | 5% 예산 재현율 | TWF | HDF | PWF | OSF | RNF |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ref, v in D3_REF.items():
        lines.append(f"| {ref} | {v:.3f} | | | | | | |")
    for name, s in summary.items():
        cols = [
            "pr_auc",
            "recall_at_budget",
            "recall_twf",
            "recall_hdf",
            "recall_pwf",
            "recall_osf",
            "recall_rnf",
        ]
        mark = " ⭐" if name == best else ""
        lines.append(f"| {name}{mark} | " + " | ".join(fmt(s[c]) for c in cols) + " |")
    lines += [
        "",
        f"## 보조 평가: UDI {TIME_BLOCK[0] + 1}~{TIME_BLOCK[1]} 통째로 테스트 (학습 HDF 7건)",
        "",
        "| 모델 | PR-AUC | HDF 재현율 |",
        "|---|---|---|",
        "| logistic_regression (D3) | 0.396 | 0.12 |",
        "| physics_rule (D3) | 0.983 | 0.37 (예산 상한 0.373) |",
    ]
    for name, m in time_rows:
        lines.append(f"| {name} | {m.pr_auc:.3f} | {m.mode_recall_at_budget['hdf']:.2f} |")
    lines += [
        "",
        f"## 점검 예산별 재현율: {best} vs 물리 규칙 (시드 5개 평균)",
        "",
        "| 하루 점검 비율 | 최고 모델 재현율 | 물리 규칙 재현율 |",
        "|---|---|---|",
    ]
    for b, rm, rr in budget_rows:
        lines.append(f"| {b:.1%} | {rm:.3f} | {rr:.3f} |")
    lines += [
        "",
        f"## 오류 분석 ({best}, 시드 0, 5% 예산)",
        "",
        f"테스트 고장 {int(t['failure'].sum())}건 중 놓친 것 {len(missed)}건, "
        f"경보 {k}개 중 잘못 울린 것 {len(false_alarm)}개.",
        "",
        "### 놓친 고장",
        "",
        md_table(missed_tbl),
        "",
        "### 잘못 울린 경보는 어떤 기계였나",
        "",
        md_table(fa_vs.rename_axis("변수"), index=True),
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
