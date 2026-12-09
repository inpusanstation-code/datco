"""이상(고장) 탐지 기준선 3종.

모두 같은 모양: fit(train) → score(test) (점수가 클수록 고장 위험이 높다).
같은 모양이라 평가 코드 하나로 공평하게 비교할 수 있다.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mqc.data.ai4i import SENSOR_COLS, add_physics_features

RAW_NUMERIC = SENSOR_COLS
PHYSICS = ["temp_diff_k", "power_w", "strain_min_nm"]
PHYSICS_NUMERIC = RAW_NUMERIC + PHYSICS
CATEGORICAL = ["type"]


class ScoreModel(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> ScoreModel: ...

    def score(self, test: pd.DataFrame) -> np.ndarray: ...


def _preprocessor(numeric: list[str]) -> ColumnTransformer:
    # 숫자는 평균 0, 표준편차 1로 맞춘다(단위가 rpm·K·분으로 제각각이라).
    # 등급(L/M/H)은 0/1 칸 세 개로 편다.
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


class PhysicsRuleModel:
    """도메인 지식 기준선: 논문에 공개된 물리 규칙을 그대로 쓴다.

    주의: 이 규칙은 데이터를 만든 시뮬레이터의 규칙과 같다(데이터 카드 발견 1).
    그래서 '공정한 경쟁자'가 아니라 '규칙을 알면 어디까지 가능한가'를 보여 주는 참고선이다.
    학습(fit)할 것이 없다.
    """

    name = "physics_rule"
    OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

    def fit(self, train: pd.DataFrame) -> PhysicsRuleModel:
        return self

    def score(self, test: pd.DataFrame) -> np.ndarray:
        d = add_physics_features(test)
        hdf = (d["temp_diff_k"] < 8.6) & (d["rpm"] < 1380)
        pwf = (d["power_w"] < 3500) | (d["power_w"] > 9000)
        osf = d["strain_min_nm"] > d["type"].map(self.OSF_LIMIT)
        hit = (hdf | pwf | osf).astype(float)
        # 규칙에 안 걸린 것끼리는 공구 마모가 클수록 위험(TWF)하다고 보고 순서를 매긴다.
        return hit.to_numpy() + d["tool_wear_min"].to_numpy() / 1000.0


class IsolationForestModel:
    """비지도 기준선: 라벨 없이 '평소와 다른 데이터'를 찾는다.

    비유: 숲에서 나무를 무작위로 자를 때, 외톨이 점은 몇 번만 잘라도 혼자 남는다.
    빨리 고립될수록 이상하다고 본다. 라벨을 쓰지 않으므로 고장 라벨이 없는 현장에서도 쓸 수 있다.
    """

    name = "isolation_forest"

    def __init__(
        self, seed: int = 0, n_estimators: int = 300, numeric: list[str] | None = None
    ) -> None:
        self.pipe = Pipeline(
            [
                ("prep", _preprocessor(numeric or RAW_NUMERIC)),
                ("iso", IsolationForest(n_estimators=n_estimators, random_state=seed)),
            ]
        )

    def fit(self, train: pd.DataFrame) -> IsolationForestModel:
        self.pipe.fit(add_physics_features(train))  # 라벨 열은 쓰지 않는다
        return self

    def score(self, test: pd.DataFrame) -> np.ndarray:
        return -self.pipe.score_samples(
            add_physics_features(test)
        )  # 원래는 '정상일수록 큼' → 부호를 뒤집는다


class LogisticModel:
    """지도 기준선: 고장 라벨을 보고 '고장일 확률'을 배우는 가장 단순한 모델.

    class_weight='balanced': 고장이 3.4%뿐이라, 고장 한 건을 틀리면 더 크게 혼나게 한다.
    """

    name = "logistic_regression"

    def __init__(self, numeric: list[str] | None = None, seed: int = 0) -> None:
        self.numeric = numeric or RAW_NUMERIC
        self.pipe = Pipeline(
            [
                ("prep", _preprocessor(self.numeric)),
                (
                    "clf",
                    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
                ),
            ]
        )

    def fit(self, train: pd.DataFrame) -> LogisticModel:
        self.pipe.fit(add_physics_features(train), train["failure"])
        return self

    def score(self, test: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(add_physics_features(test))[:, 1]

    def coefficients(self) -> dict[str, float]:
        names = self.pipe.named_steps["prep"].get_feature_names_out()
        coefs = self.pipe.named_steps["clf"].coef_[0]
        return {n.split("__", 1)[1]: round(float(c), 3) for n, c in zip(names, coefs, strict=True)}


class GradientBoostingModel:
    """트리 모델: '스무고개' 나무를 여러 그루 차례로 키워, 앞 나무가 틀린 것을 다음 나무가 고친다.

    로지스틱(직선 하나)과 달리 '온도차 < 8.6 그리고 회전 < 1380' 같은
    조건의 조합이나 '양 끝'을 자연스럽게 표현할 수 있다.
    """

    name = "gradient_boosting"

    def __init__(self, numeric: list[str] | None = None, seed: int = 0) -> None:
        self.numeric = numeric or RAW_NUMERIC
        self.pipe = Pipeline(
            [
                ("prep", _preprocessor(self.numeric)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        max_iter=300,
                        learning_rate=0.05,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, train: pd.DataFrame) -> GradientBoostingModel:
        self.pipe.fit(add_physics_features(train), train["failure"])
        return self

    def score(self, test: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(add_physics_features(test))[:, 1]
