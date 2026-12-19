"""SECOM 로더·전처리 테스트 (가짜 작은 파일로, 원본 없이)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqc.data import secom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _write_fake(d: Path, n=60, s=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, s))
    x[:, 1] = 3.0  # 값이 하나뿐인 센서
    x[: int(n * 0.7), 2] = np.nan  # 결측 70% 센서
    y = np.where(np.arange(n) % 6 == 0, 1, -1)
    x[y == 1, 0] += 3  # s000 이 불량과 관련
    (d / "secom.data").write_text(
        "\n".join(" ".join("NaN" if np.isnan(v) else f"{v:.4f}" for v in row) for row in x)
    )
    # 일부러 시각을 거꾸로 써서 정렬을 확인
    stamps = pd.date_range("2008-07-19", periods=n, freq="h")[::-1]
    (d / "secom_labels.data").write_text(
        "\n".join(f'{lab} "{t:%d/%m/%Y %H:%M:%S}"' for lab, t in zip(y, stamps, strict=True))
    )
    return d


def test_load_sorts_by_time_and_maps_labels(tmp_path):
    df = secom.load(_write_fake(tmp_path), strict=False)
    assert df["timestamp"].is_monotonic_increasing
    assert set(df["failure"]) == {0, 1} and df["failure"].sum() == 10
    assert secom.sensor_cols(df) == [f"s{i:03d}" for i in range(6)]


def test_strict_checks_expected_shape(tmp_path):
    with pytest.raises(secom.SecomValidationError):
        secom.load(_write_fake(tmp_path))


def test_select_sensors_drops_constant_and_mostly_missing(tmp_path):
    df = secom.load(_write_fake(tmp_path), strict=False)
    cols = secom.select_sensors(df)
    assert "s001" not in cols and "s002" not in cols and "s000" in cols


def test_time_split_keeps_order(tmp_path):
    df = secom.load(_write_fake(tmp_path), strict=False)
    tr, te = secom.time_split(df)
    assert len(te) == 12 and tr["timestamp"].max() < te["timestamp"].min()


def test_models_run_end_to_end(tmp_path):
    from run_secom import MODELS, fit_eval

    df = secom.load(_write_fake(tmp_path, n=120), strict=False)
    tr, te = secom.time_split(df)
    for make, _ in MODELS.values():
        m, n_cols = fit_eval(make, tr, te, 0)
        assert 0 <= m.pr_auc <= 1 and n_cols == 4
