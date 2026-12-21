"""범용화 1단계: SECOM(반도체, 센서 590개)에 같은 평가 틀 적용.

준비: uv run python scripts/run_secom.py --download   (UCI 접속 가능한 PC에서)
실행: uv run python scripts/run_secom.py               → runs.jsonl, docs/results/secom_baselines.md
AI4I 와 같은 규칙: 층화 80/20 × 시드 5개 PR-AUC + 점검 예산 5% 재현율 + 보조로 시간 순 분할.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mqc.data import secom
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

OUT = Path("docs/results/secom_baselines.md")

MODELS = {
    "isolation_forest": (
        lambda s: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            IsolationForest(n_estimators=300, random_state=s),
        ),
        "비지도: AI4I 에서는 0.086 으로 약했다. 센서가 많으면 '튀는 웨이퍼'가 잡힐 수 있다",
    ),
    "logistic_l1": (
        lambda s: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                l1_ratio=1.0, C=0.05, solver="liblinear", class_weight="balanced", random_state=s
            ),
        ),
        "센서 수백 개 중 소수만 중요하다면 L1(쓸모없는 센서 가중치를 0으로)이 유리하다",
    ),
    "gradient_boosting": (
        lambda s: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=s
        ),
        "AI4I 최고 모델. 결측을 스스로 처리한다. 다만 불량 104개로는 과적합 위험이 크다",
    ),
}


def score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return -model.decision_function(x)  # IsolationForest: 작을수록 이상 → 부호 반전


def fit_eval(make, train, test, seed):
    cols = secom.select_sensors(train)
    m = make(seed)
    if isinstance(m[-1] if hasattr(m, "__getitem__") else m, IsolationForest):
        m.fit(train[cols])
    else:
        m.fit(train[cols], train["failure"])
    return anomaly.evaluate(test, score(m, test[cols])), len(cols)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args(argv)
    if args.download:
        print("받음:", secom.download())
    df = secom.load()
    lines = [
        "| 모델 | PR-AUC (무작위 분할) | 5% 예산 재현율 | 시간 순 분할 PR-AUC |",
        "|---|---|---|---|",
        f"| 무작위 기준 | {df['failure'].mean():.3f} | 0.050 | - |",
    ]
    for name, (make, hyp) in MODELS.items():
        res, n_cols = [], 0
        for s in anomaly.SEEDS:
            tr, te = train_test_split(
                df, test_size=anomaly.TEST_SIZE, stratify=df["failure"], random_state=s
            )
            r, n_cols = fit_eval(make, tr, te, s)
            res.append(r)
        summ = anomaly.summarize(res)
        tb, _ = fit_eval(make, *secom.time_split(df), 0)
        metrics = {k: round(v[0], 4) for k, v in summ.items()} | {
            "pr_auc_std": round(summ["pr_auc"][1], 4),
            "timesplit_pr_auc": round(tb.pr_auc, 4),
        }
        Tracker().log(
            Run(
                name=f"secom_{name}",
                hypothesis=hyp,
                params={
                    "dataset": "secom",
                    "seeds": list(anomaly.SEEDS),
                    "n_sensors_used": n_cols,
                    "max_missing": 0.5,
                },
                metrics=metrics,
                status="success",
                conclusion=f"PR-AUC {metrics['pr_auc']:.3f}±{metrics['pr_auc_std']:.3f}, "
                f"시간 분할 {tb.pr_auc:.3f}",
            )
        )
        lines.append(
            f"| {name} | {summ['pr_auc'][0]:.3f} ± {summ['pr_auc'][1]:.3f} | "
            f"{summ['recall_at_budget'][0]:.3f} | {tb.pr_auc:.3f} |"
        )
    OUT.write_text(
        "# SECOM 기준선 (반도체 공정, 센서 590개)\n\n"
        "> 자동 생성: `uv run python scripts/run_secom.py`\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
