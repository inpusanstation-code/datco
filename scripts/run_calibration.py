"""P4: 위험 점수 0.9는 정말 '90% 확률'인가? — 확률 보정(calibration) 점검.

실행: uv run python scripts/run_calibration.py → runs.jsonl, docs/results/calibration.md
최고 모델은 class_weight="balanced"(드문 고장에 가중치)로 학습해서 점수가 실제 확률보다 높게 나올 것이다.
학습 데이터의 20%를 떼어 등위 회귀(isotonic)로 점수→확률 표를 만들고, 보정 전후를 비교한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

from mqc.anomaly.baselines import PHYSICS_NUMERIC, GradientBoostingModel
from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/results/calibration.md")
BINS = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]


def reliability(y, p):
    """점수 구간별 (건수, 평균 점수, 실제 고장 비율)."""
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (p >= lo) & (p < hi)
        out.append(
            (
                int(m.sum()),
                float(p[m].mean()) if m.any() else np.nan,
                float(y[m].mean()) if m.any() else np.nan,
            )
        )
    return out


def main() -> None:
    df = ai4i.load(RAW)
    res = {"raw": [], "isotonic": []}
    rel = {"raw": [], "isotonic": []}
    for s in anomaly.SEEDS:
        train, test = anomaly.random_split(df, s)
        fit, cal = train_test_split(train, test_size=0.2, random_state=s, stratify=train["failure"])
        model = GradientBoostingModel(numeric=PHYSICS_NUMERIC, seed=s).fit(fit)
        iso = IsotonicRegression(out_of_bounds="clip").fit(model.score(cal), cal["failure"])
        y = test["failure"].to_numpy()
        raw = model.score(test)
        for name, p in (("raw", raw), ("isotonic", iso.predict(raw))):
            res[name].append(
                (
                    brier_score_loss(y, p),
                    average_precision_score(y, p),
                    float(p.mean()),
                    float(y.mean()),
                )
            )
            rel[name].append(reliability(y, p))
    lines = [
        "| 점수 | Brier (낮을수록 좋음) | PR-AUC | 평균 점수 | 실제 고장률 |",
        "|---|---|---|---|---|",
    ]
    metrics = {}
    for name, label in (("raw", "보정 전"), ("isotonic", "등위 회귀 보정")):
        b, ap, mp, my = np.mean(res[name], axis=0)
        metrics |= {
            f"{name}_brier": round(b, 5),
            f"{name}_pr_auc": round(ap, 4),
            f"{name}_mean_score": round(mp, 4),
        }
        lines.append(f"| {label} | {b:.4f} | {ap:.3f} | {mp:.3f} | {my:.3f} |")
    lines += [
        "",
        "## 구간별: 점수가 이 정도일 때 실제로 고장 난 비율 (시드 5개 합산)",
        "",
        "| 점수 구간 | 보정 전 건수 | 보정 전 실제 고장률 | 보정 후 건수 | 보정 후 실제 고장률 |",
        "|---|---|---|---|---|",
    ]
    for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
        cells = []
        for name in ("raw", "isotonic"):
            n = sum(r[i][0] for r in rel[name])
            hits = sum(r[i][0] * r[i][2] for r in rel[name] if r[i][0])
            cells += [str(n), "-" if n == 0 else f"{hits / n:.2f}"]
        lines.append(f"| {lo:.1f}~{min(hi, 1):.1f} | " + " | ".join(cells) + " |")
    Tracker().log(
        Run(
            name="calibration_gb_physics",
            hypothesis="balanced 가중치 때문에 보정 전 평균 점수가 실제 고장률(3.4%)보다 크고, "
            "등위 회귀 보정이 Brier 를 낮추면서 PR-AUC 는 거의 유지한다",
            params={
                "model": "gradient_boosting_physics",
                "calibrator": "isotonic",
                "calibration_split": 0.2,
                "seeds": list(anomaly.SEEDS),
            },
            metrics=metrics,
            status="success",
            conclusion=f"Brier {metrics['raw_brier']:.4f}→{metrics['isotonic_brier']:.4f}, "
            f"PR-AUC {metrics['raw_pr_auc']:.3f}→{metrics['isotonic_pr_auc']:.3f}",
        )
    )
    OUT.write_text(
        "# 확률 보정: 위험 점수를 '진짜 확률'로\n\n"
        "> 자동 생성: `uv run python scripts/run_calibration.py` · 시드 5개 평균\n\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
