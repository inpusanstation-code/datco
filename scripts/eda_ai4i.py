"""AI4I 탐색 분석 → docs/DATA_CARD.md 생성 + 평가 도구 점검(무작위 점수) 실험 기록.

실행: uv run python scripts/eda_ai4i.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mqc.data import ai4i
from mqc.eval import anomaly
from mqc.tracking import Run, Tracker

RAW = Path("data/raw/ai4i2020.csv")
OUT = Path("docs/DATA_CARD.md")


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.to_list()) + " |")
    return "\n".join(lines)


def main() -> None:
    df = ai4i.add_physics_features(ai4i.load(RAW))
    q = ai4i.label_quirks(df)
    digest = ai4i.sha256(RAW)

    # 1) 고장 유형별 건수
    modes = pd.DataFrame(
        {
            "유형": ["TWF 공구 마모", "HDF 열 방출", "PWF 동력", "OSF 과부하", "RNF 무작위"],
            "건수": [q[f"n_{m}"] for m in ai4i.FAILURE_MODES],
        }
    )

    # 2) 공개된 생성 규칙(Matzka 2020)으로 라벨이 재현되는지
    thr = df["type"].map({"L": 11000, "M": 12000, "H": 13000})
    rules = {
        "hdf": (df["temp_diff_k"] < 8.6) & (df["rpm"] < 1380),
        "pwf": (df["power_w"] < 3500) | (df["power_w"] > 9000),
        "osf": df["strain_min_nm"] > thr,
    }
    rule_rows = []
    for m, r in rules.items():
        rule_rows.append(
            {
                "유형": m.upper(),
                "규칙": {
                    "hdf": "온도차 < 8.6K 그리고 회전 < 1380rpm",
                    "pwf": "동력 < 3500W 또는 > 9000W",
                    "osf": "마모x토크 > 11000/12000/13000 (L/M/H)",
                }[m],
                "규칙 해당": int(r.sum()),
                "라벨": int(df[m].sum()),
                "일치": int((r & (df[m] == 1)).sum()),
            }
        )
    any_rule = rules["hdf"] | rules["pwf"] | rules["osf"]
    fail = df["failure"] == 1
    rule_tp, rule_fp = int((any_rule & fail).sum()), int((any_rule & ~fail).sum())

    # 3) TWF 와 공구 마모
    twf = (
        df.groupby(pd.cut(df["tool_wear_min"], [-1, 150, 200, 220, 240, 260]), observed=True)["twf"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"tool_wear_min": "공구 마모(분)", "sum": "TWF", "count": "행 수"})
    )

    # 4) UDI(시간 순서) 구간별
    dec = (
        df.groupby(pd.qcut(df["udi"], 10), observed=True)
        .agg(
            고장률=("failure", "mean"),
            HDF=("hdf", "sum"),
            공기온도=("air_temp_k", "mean"),
            온도차=("temp_diff_k", "mean"),
        )
        .round(3)
        .reset_index()
        .rename(columns={"udi": "UDI 구간"})
    )

    # 5) 정상 vs 고장 중앙값
    feats = [
        "air_temp_k",
        "process_temp_k",
        "rpm",
        "torque_nm",
        "tool_wear_min",
        "temp_diff_k",
        "power_w",
        "strain_min_nm",
    ]
    med = df.groupby("failure")[feats].median().T.round(1).reset_index()
    med.columns = ["변수", "정상(0) 중앙값", "고장(1) 중앙값"]

    # 6) 평가 도구 점검: 무작위 점수는 PR-AUC ≈ 고장 비율 이어야 한다
    results = []
    for seed in anomaly.SEEDS:
        _, test = anomaly.random_split(df, seed)
        scores = np.random.default_rng(seed).random(len(test))
        results.append(anomaly.evaluate(test, scores))
    s = anomaly.summarize(results)
    base_rate = q["failures"] / q["rows"]
    multi = int((df.loc[fail, ai4i.FAILURE_MODES].sum(axis=1) >= 2).sum())
    ok = abs(s["pr_auc"][0] - base_rate) < 0.02
    Tracker().log(
        Run(
            name="sanity_random_scores",
            hypothesis="무작위 점수의 PR-AUC 는 고장 비율(약 0.034)과 비슷하고, 5% 예산 재현율은 약 5% 다",
            params={
                "model": "random",
                "seeds": list(anomaly.SEEDS),
                "budget": anomaly.ALERT_BUDGET,
            },
            metrics={k: round(v[0], 4) for k, v in s.items() if not np.isnan(v[0])},
            data={"path": str(RAW), "sha256": digest, "split": "stratified_random_80_20"},
            status="success" if ok else "failed",
            conclusion=(
                f"PR-AUC {s['pr_auc'][0]:.3f}±{s['pr_auc'][1]:.3f} vs 고장 비율 {base_rate:.3f}. "
                + ("평가 도구가 기대대로 동작" if ok else "평가 도구 점검 필요")
            ),
        )
    )

    text = f"""# 데이터 카드: AI4I 2020 Predictive Maintenance

> 자동 생성: `uv run python scripts/eda_ai4i.py` · 해석 부분은 사람이 씀

## 기본 정보
- 출처: UCI Machine Learning Repository, doi:10.24432/C5HS5C · 라이선스 CC BY 4.0
- 논문: S. Matzka, "Explainable AI for Predictive Maintenance Applications", AI4I 2020
- **실제 공장 데이터가 아니라, 실제를 흉내 내 만든 합성 데이터**다.
- 파일 sha256: `{digest}`
- 행 {q["rows"]:,}개, 고장 {q["failures"]}건 (**{base_rate:.1%}**), 제품 등급 L/M/H = 6000/2997/1003

## 고장 유형
{md_table(modes)}

- 고장 1건에 유형이 2개 이상인 경우도 있다 ({multi}건).
- **라벨 특이점**: 고장인데 유형 표시가 없는 행 {q["failure_without_mode"]}건,
  유형(RNF)은 있는데 고장 아님 {q["mode_without_failure"]}건. 지우지 않고 그대로 둔다.

## 발견 1. 고장 유형 3개는 공개된 규칙으로 100% 재현된다
{md_table(pd.DataFrame(rule_rows))}

세 규칙 중 하나라도 해당하면 고장이라고 하면: 맞힌 고장 {rule_tp}건, 잘못 울린 경보 {rule_fp}건,
놓친 고장 {q["failures"] - rule_tp}건 (대부분 TWF, 나머지는 RNF와 유형 없는 고장).

**의미**: 이 데이터는 시뮬레이터가 규칙대로 만든 것이라, 머신러닝 모델 점수가 높게 나와도
"제조를 잘 이해해서"가 아니라 "시뮬레이터의 규칙을 다시 찾아내서"일 수 있다. 그래서
1) 물리 규칙 기준선을 **반드시** 같이 보고, 2) 규칙을 모르는 상태에서 데이터만으로 얼마나 따라가는지,
3) 규칙으로 안 잡히는 TWF를 얼마나 잡는지를 따로 본다.

## 발견 2. TWF(공구 마모 고장)는 마모 200~240분 구간에 몰려 있다
{md_table(twf)}

200분 넘으면 위험이 급격히 오르지만, 그 구간에서도 대부분은 고장이 나지 않는다 (무작위성).
→ "확정 예측"보다 "위험 점수"로 다뤄야 한다.

## 발견 3. UDI(행 번호)는 사실상 시간 순서이고, HDF는 한 시기에 몰려 있다
{md_table(dec)}

공기 온도가 시간에 따라 천천히 오르내리고, 온도차가 작아진 UDI 4000~5000 구간에 HDF가 집중된다.
→ **UDI와 제품 번호는 모델 입력에서 뺀다** (넣으면 "그 시기였다"는 정보로 HDF를 맞히는 꼼수가 됨).
→ 시간 구간을 통째로 빼는 보조 평가를 둔다: 학습 때 본 적 없는 시기(환경)에서도 통하는가.

## 정상 vs 고장 (중앙값)
{md_table(med)}

## 평가 규칙 (D2 확정, 이후 바꾸지 않음)
- **기본 분할**: 고장 유형 기준 층화 무작위 80/20, 시드 {list(anomaly.SEEDS)} → 평균 ± 표준편차
- **보조 분할**: UDI 구간 통째로 테스트 (예: 4001~5000)
- **입력에서 제외**: `udi`, `product_id`, 모든 라벨 열
- **주 지표**: PR-AUC — 고장이 {base_rate:.1%}로 드물어서 정확도는 의미 없음
  (전부 '정상'이라 해도 정확도 {1 - base_rate:.1%})
- **현장 지표**: 점검 예산 {anomaly.ALERT_BUDGET:.0%}에서의 재현율 —
  "하루에 전체의 5%만 점검할 수 있을 때, 실제 고장 중 몇 %를 미리 잡나"
- **유형별 재현율**: 같은 예산에서 TWF/HDF/PWF/OSF/RNF 각각
- **평가 도구 점검**: 무작위 점수 PR-AUC {s["pr_auc"][0]:.3f} ± {s["pr_auc"][1]:.3f}
  (고장 비율 {base_rate:.3f}과 비슷해야 정상) → {"통과" if ok else "실패"}
"""
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}; sanity pr_auc={s['pr_auc'][0]:.4f} base={base_rate:.4f} ok={ok}")


if __name__ == "__main__":
    main()
