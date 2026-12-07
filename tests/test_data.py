import pandas as pd
import pytest

from mqc.data import ai4i


def test_load_renames_and_validates(ai4i_like_csv):
    df = ai4i.load(ai4i_like_csv)
    assert "torque_nm" in df.columns and len(df) == 50


def test_label_quirks_counts_inconsistent_labels(ai4i_like_csv):
    q = ai4i.label_quirks(ai4i.load(ai4i_like_csv))
    assert q["failures"] == 2
    assert q["failure_without_mode"] == 1
    assert q["mode_without_failure"] == 1


def test_missing_column_raises(ai4i_like_csv, tmp_path):
    df = pd.read_csv(ai4i_like_csv).drop(columns=["Torque [Nm]"])
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ai4i.DataValidationError, match="Torque"):
        ai4i.load(bad)


def test_physically_impossible_rows_raise(ai4i_like_csv, tmp_path):
    df = pd.read_csv(ai4i_like_csv)
    df.loc[0, "Process temperature [K]"] = 250.0
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ai4i.DataValidationError, match="공정 온도"):
        ai4i.load(bad)
