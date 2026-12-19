"""이상(고장) 탐지 평가 규칙. D2 에 정하고, 이후 모든 실험이 똑같이 따른다.

규칙을 먼저 고정하는 이유: 결과를 본 뒤 유리한 평가 방법을 고르는 '사후 끼워 맞추기'를 막기 위해.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from mqc.data.ai4i import FAILURE_MODES

SEEDS = (0, 1, 2, 3, 4)
TEST_SIZE = 0.2
ALERT_BUDGET = 0.05  # 하루에 전체의 5%만 점검할 수 있다고 가정


def strata(df: pd.DataFrame) -> pd.Series:
    """층화 기준: 첫 번째 고장 유형 / 유형 없는 고장 / 정상. 드문 유형도 양쪽에 고르게 들어가게."""
    first_mode = df[FAILURE_MODES].idxmax(axis=1).where(df[FAILURE_MODES].max(axis=1) == 1)
    s = first_mode.fillna("none")
    s[(df["failure"] == 1) & (s == "none")] = "unlabeled_failure"
    s[(df["failure"] == 0) & (s != "none")] = "none"  # RNF 만 있고 고장 아님 → 정상으로 취급
    return s


def random_split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """기본 분할: 층화 무작위 80/20."""
    return train_test_split(df, test_size=TEST_SIZE, random_state=seed, stratify=strata(df))


def time_block_split(df: pd.DataFrame, test_start: int, test_end: int):
    """보조 분할: UDI 구간을 통째로 테스트로 뺀다 (시간이 흘러 환경이 바뀐 상황을 흉내)."""
    mask = (df["udi"] > test_start) & (df["udi"] <= test_end)
    return df[~mask], df[mask]


@dataclass(frozen=True)
class AnomalyMetrics:
    pr_auc: float
    recall_at_budget: float
    precision_at_budget: float
    mode_recall_at_budget: dict[str, float]

    def flat(self) -> dict[str, float]:
        d = {
            "pr_auc": self.pr_auc,
            "recall_at_budget": self.recall_at_budget,
            "precision_at_budget": self.precision_at_budget,
        }
        d.update({f"recall_{m}": v for m, v in self.mode_recall_at_budget.items()})
        return d


def evaluate(
    test: pd.DataFrame, scores: np.ndarray, budget: float = ALERT_BUDGET
) -> AnomalyMetrics:
    """scores: 클수록 고장 위험이 높다는 점수. 점수 상위 budget 비율을 '경보'로 본다."""
    y = test["failure"].to_numpy()
    scores = np.asarray(scores, dtype=float)
    k = max(1, int(round(budget * len(test))))
    # 동점일 때 결과가 흔들리지 않도록 안정 정렬
    alert = np.zeros(len(test), dtype=bool)
    alert[np.argsort(-scores, kind="stable")[:k]] = True
    caught = alert & (y == 1)
    mode_recall = {}
    for m in [m for m in FAILURE_MODES if m in test.columns]:  # SECOM 처럼 유형 없는 데이터 지원
        pos = (test[m].to_numpy() == 1) & (y == 1)
        mode_recall[m] = float(caught[pos].mean()) if pos.any() else float("nan")
    return AnomalyMetrics(
        pr_auc=float(average_precision_score(y, scores)),
        recall_at_budget=float(caught.sum() / max(1, y.sum())),
        precision_at_budget=float(caught.sum() / k),
        mode_recall_at_budget=mode_recall,
    )


def summarize(results: list[AnomalyMetrics]) -> dict[str, tuple[float, float]]:
    """시드별 결과 → (평균, 표준편차)."""
    flats = [r.flat() for r in results]
    with warnings.catch_warnings():  # 테스트에 없는 고장 유형은 NaN 으로 남긴다
        warnings.simplefilter("ignore", RuntimeWarning)
        return _mean_std(flats)


def _mean_std(flats: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    return {
        key: (float(np.nanmean([f[key] for f in flats])), float(np.nanstd([f[key] for f in flats])))
        for key in flats[0]
    }
