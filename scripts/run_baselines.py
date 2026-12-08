"""D3: 이상 탐지 기준선 3종 실험.

실행: uv run python scripts/run_baselines.py
결과: experiments/runs.jsonl (실험 기록), docs/results/d3_baselines.md (비교표)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mqc.anomaly.baselines import IsolationForestModel, LogisticModel, PhysicsRuleModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/d3_baselines.md")
TIME_BLOCK = (4000, 5000)  # HDF 가 몰린 시기를 통째로 테스트로

HYPOTHESES = {
    "physics_rule": "논문 규칙을 알면 HDF/PWF/OSF 는 전부 잡고, TWF 는 마모 순 정렬로 일부만 잡는다",
    "isolation_forest": "라벨 없이도 고장은 '평소와 다른 점'이라 무작위(PR-AUC 0.034)보다는 확실히 낫지만, 지도학습보다는 낮다",
    "logistic_regression": "원시 센서 5개만으로도 PR-AUC 0.3 이상. 단 규칙이 '두 조건의 AND'나 '양쪽 끝'이라 직선 모델은 HDF/PWF 를 잘 못 잡는다",
}


def make(name: str, seed: int):
    return {
        "physics_rule": lambda: PhysicsRuleModel(),
        "isolation_forest": lambda: IsolationForestModel(seed=seed),
        "logistic_regression": lambda: LogisticModel(seed=seed),
    }[name]()


def fmt(mean_std: tuple[float, float]) -> str:
    m, s = mean_std
    return "-" if np.isnan(m) else f"{m:.3f} ± {s:.3f}"


def main() -> None:
    df = ai4i.load(RAW)
    digest = ai4i.sha256(RAW)
    tracker = Tracker()
    rows, time_rows, coefs = [], [], {}

    for name in HYPOTHESES:
        results = []
        for seed in anomaly.SEEDS:
            train, test = anomaly.random_split(df, seed)
            model = make(name, seed).fit(train)
            results.append(anomaly.evaluate(test, model.score(test)))
            if name == "logistic_regression" and seed == 0:
                coefs = model.coefficients()
        s = anomaly.summarize(results)
        rows.append((name, s))
        tracker.log(
            Run(
                name=f"d3_{name}",
                hypothesis=HYPOTHESES[name],
                params={
                    "model": name,
                    "features": "raw sensors + type",
                    "seeds": list(anomaly.SEEDS),
                },
                metrics={k: round(v[0], 4) for k, v in s.items() if not np.isnan(v[0])},
                data={"sha256": digest, "split": "stratified_random_80_20"},
                status="success",
                conclusion=f"PR-AUC {fmt(s['pr_auc'])}, 5% 예산 재현율 {fmt(s['recall_at_budget'])}",
            )
        )

        # 보조 평가: 시간 구간 통째로 빼기
        train, test = anomaly.time_block_split(df, *TIME_BLOCK)
        m = anomaly.evaluate(test, make(name, 0).fit(train).score(test))
        time_rows.append((name, m, int(train["hdf"].sum()), int(test["hdf"].sum())))
        tracker.log(
            Run(
                name=f"d3_{name}_timeblock",
                hypothesis="학습 때 거의 못 본 시기(HDF 집중 구간)에서도 성능이 유지되는가",
                params={"model": name, "test_udi": list(TIME_BLOCK)},
                metrics={k: round(v, 4) for k, v in m.flat().items() if not np.isnan(v)},
                data={"sha256": digest, "split": f"time_block_{TIME_BLOCK[0]}_{TIME_BLOCK[1]}"},
                status="success",
                conclusion=f"PR-AUC {m.pr_auc:.3f}, HDF 재현율 {m.mode_recall_at_budget['hdf']:.2f}",
            )
        )

    keys = [
        "pr_auc",
        "recall_at_budget",
        "precision_at_budget",
        "recall_twf",
        "recall_hdf",
        "recall_pwf",
        "recall_osf",
        "recall_rnf",
    ]
    head = "| 모델 | PR-AUC | 5% 예산 재현율 | 5% 예산 정밀도 | TWF | HDF | PWF | OSF | RNF |"
    lines = [head, "|" + "---|" * 9]
    lines.append("| (무작위, D2 점검) | 0.036 ± 0.002 | 0.047 | 0.032 | | | | | |")
    for name, s in rows:
        lines.append(f"| {name} | " + " | ".join(fmt(s[k]) for k in keys) + " |")
    tlines = [
        "| 모델 | PR-AUC | 5% 예산 재현율 | HDF 재현율 | 학습 HDF 수 | 테스트 HDF 수 |",
        "|---|---|---|---|---|---|",
    ]
    for name, m, tr, te in time_rows:
        tlines.append(
            f"| {name} | {m.pr_auc:.3f} | {m.recall_at_budget:.3f} | "
            f"{m.mode_recall_at_budget['hdf']:.2f} | {tr} | {te} |"
        )
    coef_lines = ["| 입력 | 계수 |", "|---|---|"] + [
        f"| {k} | {v:+.3f} |" for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "# D3 결과: 이상 탐지 기준선 3종\n\n"
        "> 자동 생성: `uv run python scripts/run_baselines.py` · 해석은 작업 일지/학습 노트 03\n\n"
        "## 기본 평가 (층화 무작위 80/20, 시드 5개, 평균 ± 표준편차)\n"
        "유형별 열(TWF~RNF)은 5% 점검 예산에서의 유형별 재현율.\n\n"
        + "\n".join(lines)
        + f"\n\n## 보조 평가: 시간 구간 UDI {TIME_BLOCK[0] + 1}~{TIME_BLOCK[1]} 을 통째로 테스트\n\n"
        + "\n".join(tlines)
        + "\n\n## 로지스틱 회귀 계수 (시드 0, 표준화된 입력 기준)\n"
        "계수가 +면 값이 클수록 고장 쪽, -면 작을수록 고장 쪽.\n\n" + "\n".join(coef_lines) + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
