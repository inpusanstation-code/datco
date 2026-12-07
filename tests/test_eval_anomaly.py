import numpy as np
import pandas as pd

from mqc.data import ai4i
from mqc.eval import anomaly


def _toy(n=1000, n_fail=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"udi": range(1, n + 1), "failure": 0})
    for m in ai4i.FAILURE_MODES:
        df[m] = 0
    idx = rng.choice(n, n_fail, replace=False)
    df.loc[idx, "failure"] = 1
    df.loc[idx[:25], "osf"] = 1
    df.loc[idx[25:], "twf"] = 1
    return df


def test_perfect_scores_give_perfect_metrics():
    df = _toy()
    m = anomaly.evaluate(df, df["failure"].to_numpy().astype(float))
    assert m.pr_auc == 1.0
    assert m.recall_at_budget == 1.0  # 50건 = 5% 예산 안에 다 들어감
    assert m.mode_recall_at_budget["osf"] == 1.0
    assert np.isnan(m.mode_recall_at_budget["hdf"])  # 해당 유형이 없으면 NaN


def test_random_scores_near_base_rate():
    df = _toy()
    rng = np.random.default_rng(1)
    prs = [anomaly.evaluate(df, rng.random(len(df))).pr_auc for _ in range(20)]
    assert abs(np.mean(prs) - 0.05) < 0.02


def test_random_split_keeps_rare_modes_on_both_sides():
    df = _toy()
    train, test = anomaly.random_split(df, seed=0)
    assert len(test) == 200
    assert test["osf"].sum() == 5 and train["osf"].sum() == 20


def test_strata_handles_label_quirks():
    df = _toy(n=10, n_fail=0)
    df.loc[0, "failure"] = 1  # 유형 없는 고장
    df.loc[1, "rnf"] = 1  # 고장 아닌 RNF
    s = anomaly.strata(df)
    assert s[0] == "unlabeled_failure" and s[1] == "none"


def test_time_block_split():
    df = _toy()
    train, test = anomaly.time_block_split(df, 400, 500)
    assert len(test) == 100 and test["udi"].min() == 401


def test_summarize_mean_std():
    df = _toy()
    ms = [anomaly.evaluate(df, df["failure"].to_numpy() * 1.0) for _ in range(3)]
    s = anomaly.summarize(ms)
    assert s["pr_auc"] == (1.0, 0.0)


def test_physics_features():
    df = pd.DataFrame(
        {
            "process_temp_k": [310.0],
            "air_temp_k": [300.0],
            "torque_nm": [40.0],
            "rpm": [1500],
            "tool_wear_min": [100],
        }
    )
    out = ai4i.add_physics_features(df)
    assert out["temp_diff_k"][0] == 10.0
    assert round(out["power_w"][0]) == 6283
    assert out["strain_min_nm"][0] == 4000
