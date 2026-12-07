"""AI4I 2020 Predictive Maintenance 데이터 (UCI, CC BY 4.0).

밀링(깎는) 기계 10,000건의 공정 기록. 각 행에 온도·회전속도·토크·공구 마모와
고장 여부(+고장 유형 5가지)가 있다. 출처: https://doi.org/10.24432/C5HS5C
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
)
DEFAULT_PATH = Path("data/raw/ai4i2020.csv")

# 원본 열 이름 -> 코드에서 쓰기 쉬운 이름
COLUMNS = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
    "TWF": "twf",  # Tool Wear Failure: 공구 마모 고장
    "HDF": "hdf",  # Heat Dissipation Failure: 열 방출 고장
    "PWF": "pwf",  # Power Failure: 동력 고장
    "OSF": "osf",  # Overstrain Failure: 과부하 고장
    "RNF": "rnf",  # Random Failure: 무작위 고장
}
FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]
SENSOR_COLS = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]


class DataValidationError(ValueError):
    pass


def download(dest: Path = DEFAULT_PATH, url: str = UCI_ZIP_URL) -> Path:
    """UCI 에서 zip 을 받아 CSV 만 꺼내 저장한다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (고정 URL)
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        dest.write_bytes(zf.read(name))
    return dest


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path = DEFAULT_PATH, strict: bool = True) -> pd.DataFrame:
    """CSV 를 읽고 열 이름을 바꾼 뒤, 데이터가 기대와 맞는지 검사한다."""
    df = pd.read_csv(path, encoding="utf-8-sig")  # 엑셀 등에서 저장하면 맨 앞에 BOM 이 붙기도 한다
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise DataValidationError(f"열이 없습니다: {sorted(missing)}")
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    validate(df, strict=strict)
    return df


def validate(df: pd.DataFrame, strict: bool = True) -> None:
    """'데이터가 맞다고 믿기 전에 확인한다' — 실험 결과의 신뢰는 여기서 시작한다."""
    problems: list[str] = []
    if df[SENSOR_COLS].isna().any().any():
        problems.append("센서 값에 빈칸(NaN)이 있습니다")
    if not set(df["type"].unique()) <= {"L", "M", "H"}:
        problems.append(f"알 수 없는 제품 등급: {set(df['type'].unique()) - {'L', 'M', 'H'}}")
    if (df["process_temp_k"] < df["air_temp_k"]).any():
        problems.append("공정 온도가 공기 온도보다 낮은 행이 있습니다")
    for col in ["failure", *FAILURE_MODES]:
        if not set(df[col].unique()) <= {0, 1}:
            problems.append(f"{col} 에 0/1 이 아닌 값이 있습니다")
    if df["udi"].duplicated().any():
        problems.append("UDI(행 번호)가 중복됩니다")
    # 원본 데이터는 'failure=1 인데 고장 유형이 없는 행'과 그 반대 행이 있다고 알려져 있다.
    # 오류로 막지 않고 label_quirks() 로 세어 데이터 카드에 기록한다 (실제 건수는 받은 뒤 확인).
    if strict and problems:
        raise DataValidationError("; ".join(problems))


def label_quirks(df: pd.DataFrame) -> dict[str, int]:
    """라벨의 특이한 점을 세어 데이터 카드에 남긴다."""
    any_mode = df[FAILURE_MODES].max(axis=1)
    return {
        "rows": len(df),
        "failures": int(df["failure"].sum()),
        "failure_without_mode": int(((df["failure"] == 1) & (any_mode == 0)).sum()),
        "mode_without_failure": int(((df["failure"] == 0) & (any_mode == 1)).sum()),
        **{f"n_{m}": int(df[m].sum()) for m in FAILURE_MODES},
    }


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """물리적으로 의미 있는 파생 변수.

    - temp_diff_k: 공정 온도 - 공기 온도 (열이 얼마나 잘 빠지나)
    - power_w: 토크 x 각속도 = 기계가 쓰는 동력(와트)
    - strain_min_nm: 공구 마모 x 토크 (닳은 공구에 걸리는 부담)
    """
    out = df.copy()
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    out["power_w"] = out["torque_nm"] * out["rpm"] * 2 * np.pi / 60
    out["strain_min_nm"] = out["tool_wear_min"] * out["torque_nm"]
    return out


# 모델 입력에서 빼야 하는 열: 행 번호/제품 번호는 '언제 만들어졌나'를 몰래 알려 준다.
ID_COLS = ["udi", "product_id"]
LABEL_COLS = ["failure", *FAILURE_MODES]
