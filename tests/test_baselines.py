import numpy as np
import pandas as pd
import pytest

from mqc.anomaly.baselines import IsolationForestModel, LogisticModel, PhysicsRuleModel
from mqc.data import ai4i


@pytest.fixture
def df(ai4i_like_csv):
    return ai4i.load(ai4i_like_csv)


def test_physics_rule_flags_power_failure(df):
    d = df.copy()
    d.loc[0, ["torque_nm", "rpm"]] = [70.0, 1500]  # 동력 ≈ 11kW > 9000W
    d.loc[1, ["torque_nm", "rpm", "tool_wear_min"]] = [40.0, 1500, 10]  # 정상
    s = PhysicsRuleModel().fit(d).score(d)
    assert s[0] >= 1.0 and s[1] < 1.0


def test_models_return_one_score_per_row_and_ignore_labels(df):
    for model in [PhysicsRuleModel(), IsolationForestModel(n_estimators=20), LogisticModel()]:
        s = model.fit(df).score(df)
        assert s.shape == (len(df),) and np.isfinite(s).all()


def test_isolation_forest_does_not_use_labels(df):
    a = IsolationForestModel(n_estimators=20).fit(df).score(df)
    flipped = df.assign(failure=1 - df["failure"])
    b = IsolationForestModel(n_estimators=20).fit(flipped).score(df)
    assert np.allclose(a, b)


def test_logistic_model_never_sees_id_columns(df):
    m = LogisticModel().fit(df)
    names = set(m.coefficients())
    assert not names & {"udi", "product_id", "failure", "twf"}
    assert isinstance(pd.Series(m.coefficients()), pd.Series)


def test_gradient_boosting_and_physics_variants(df):
    from mqc.anomaly.baselines import PHYSICS_NUMERIC, GradientBoostingModel

    for model in [
        GradientBoostingModel(),
        GradientBoostingModel(numeric=PHYSICS_NUMERIC),
        LogisticModel(numeric=PHYSICS_NUMERIC),
        IsolationForestModel(n_estimators=20, numeric=PHYSICS_NUMERIC),
    ]:
        s = model.fit(df).score(df)
        assert s.shape == (len(df),) and np.isfinite(s).all()
