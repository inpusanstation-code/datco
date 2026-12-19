"""SECOM (UCI, 반도체 공정, CC BY 4.0) 로더와 전처리.

AI4I(합성, 센서 5개)와 정반대 성격의 '진짜 공장' 데이터로 같은 평가 틀이 통하는지 본다.
- 1,567개 웨이퍼(생산 단위) × 센서 590개, 불량(fail) 104개(6.6%)
- 센서 이름이 없다(익명). 결측(빈칸)이 많고, 값이 하나뿐인 센서도 있다.
- 각 행에 시각이 있다 → '과거로 학습, 미래로 평가' 분할이 가능하다.

UCI 파일: secom.data (공백 구분, 결측 'NaN'), secom_labels.data (라벨 -1/1, "날짜 시각")
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
RAW_DIR = Path("data/raw/secom")
EXPECTED = {"rows": 1567, "sensors": 590, "fails": 104}


class SecomValidationError(ValueError):
    pass


def download(dest: Path = RAW_DIR, url: str = UCI_ZIP_URL) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (고정된 UCI 주소)
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in ("secom.data", "secom_labels.data"):
        (dest / name).write_bytes(z.read(name))
    return dest


def load(raw_dir: Path = RAW_DIR, strict: bool = True) -> pd.DataFrame:
    """반환: 센서 열 s000..s589 + failure(0/1) + timestamp, 시각 순으로 정렬."""
    x = pd.read_csv(raw_dir / "secom.data", sep=r"\s+", header=None, na_values="NaN")
    x.columns = [f"s{i:03d}" for i in range(x.shape[1])]
    # 한 줄 예: -1 "19/07/2008 11:55:00"  (날짜·시각이 따옴표 하나로 묶여 있다)
    lab = pd.read_csv(
        raw_dir / "secom_labels.data", sep=" ", header=None, names=["label", "stamp"], quotechar='"'
    )
    if len(x) != len(lab):
        raise SecomValidationError(f"센서 행 {len(x)} != 라벨 행 {len(lab)}")
    df = x.assign(
        failure=(lab["label"] == 1).astype(int).to_numpy(),
        timestamp=pd.to_datetime(lab["stamp"], format="%d/%m/%Y %H:%M:%S").to_numpy(),
    )
    if strict:
        got = {"rows": len(df), "sensors": x.shape[1], "fails": int(df["failure"].sum())}
        if got != EXPECTED:
            raise SecomValidationError(f"예상 {EXPECTED}, 실제 {got}")
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def sensor_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("s") and c[1:].isdigit()]


def select_sensors(train: pd.DataFrame, max_missing: float = 0.5) -> list[str]:
    """학습 데이터만 보고 쓸 센서를 고른다: 결측이 절반 넘거나 값이 하나뿐인 센서는 버린다.

    테스트 데이터까지 보고 고르면 '미래 정보'가 새어 들어간다(누수).
    """
    cols = sensor_cols(train)
    miss = train[cols].isna().mean()
    nunique = train[cols].nunique(dropna=True)
    return [c for c in cols if miss[c] <= max_missing and nunique[c] > 1]


def time_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """시각 순 정렬된 df 의 앞 80% = 학습, 뒤 20% = 평가 (실제 운영과 같은 방향)."""
    cut = int(np.floor(len(df) * (1 - test_frac)))
    return df.iloc[:cut], df.iloc[cut:]
