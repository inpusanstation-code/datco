import numpy as np
import pandas as pd
import pytest

from mqc.data.ai4i import COLUMNS


@pytest.fixture
def ai4i_like_csv(tmp_path):
    """원본과 같은 열 구조의 작은 가짜 데이터 (실제 값 아님, 테스트 전용)."""
    rng = np.random.default_rng(0)
    n = 50
    air = rng.normal(300, 2, n)
    df = pd.DataFrame(
        {
            "UDI": range(1, n + 1),
            "Product ID": [f"L{i:05d}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": air,
            "Process temperature [K]": air + 10,
            "Rotational speed [rpm]": rng.integers(1200, 2800, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": 0,
            "TWF": 0,
            "HDF": 0,
            "PWF": 0,
            "OSF": 0,
            "RNF": 0,
        }
    )
    df.loc[3, ["Machine failure", "OSF"]] = 1
    df.loc[7, "Machine failure"] = 1  # 유형 없는 고장
    df.loc[9, "RNF"] = 1  # 고장 표시 없는 RNF
    assert list(df.columns) == list(COLUMNS)
    path = tmp_path / "ai4i.csv"
    df.to_csv(path, index=False)
    return path
