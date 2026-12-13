import pandas as pd
import pytest

from mqc.copilot import Copilot, RiskModel, diagnose
from mqc.llm import FakeProvider
from mqc.rag.corpus import load_corpus
from mqc.rag.retrieval import BM25, chunk_corpus


def _row(**kw):
    base = dict(
        udi=1,
        product_id="L1",
        type="L",
        air_temp_k=300.0,
        process_temp_k=310.0,
        rpm=1500,
        torque_nm=40.0,
        tool_wear_min=50,
        failure=0,
        twf=0,
        hdf=0,
        pwf=0,
        osf=0,
        rnf=0,
    )
    base.update(kw)
    return pd.Series(base)


def test_diagnose_normal_has_no_findings():
    assert diagnose(_row()) == []


@pytest.mark.parametrize(
    "kw,mode,status",
    [
        (dict(tool_wear_min=210), "TWF", "위반"),
        (dict(tool_wear_min=185), "TWF", "주의"),
        (dict(process_temp_k=308.0, rpm=1300), "HDF", "위반"),
        (dict(torque_nm=70.0, rpm=1500), "PWF", "위반"),  # 약 11 kW
        (dict(torque_nm=10.0, rpm=2500), "PWF", "위반"),  # 약 2.6 kW
        (dict(torque_nm=56.0, tool_wear_min=199), "OSF", "위반"),  # 11,144 > 11,000
        (dict(torque_nm=50.0, tool_wear_min=199), "OSF", "주의"),  # 9,950 = 90%
    ],
)
def test_diagnose_matches_procedure_thresholds(kw, mode, status):
    found = {(f.mode, f.status) for f in diagnose(_row(**kw))}
    assert (mode, status) in found


def test_osf_limit_depends_on_grade():
    row = dict(torque_nm=58.0, tool_wear_min=199)  # 11,542
    assert any(f.mode == "OSF" and f.status == "위반" for f in diagnose(_row(type="L", **row)))
    assert not any(f.status == "위반" for f in diagnose(_row(type="H", **row)) if f.mode == "OSF")


def _train(n=400):
    import numpy as np

    rng = np.random.default_rng(0)
    rows = [
        _row(udi=i, torque_nm=float(rng.normal(40, 8)), tool_wear_min=int(rng.integers(0, 230)))
        for i in range(n)
    ]
    df = pd.DataFrame(rows)
    df.loc[df["torque_nm"] * df["tool_wear_min"] > 9000, ["failure", "osf"]] = 1
    return df


def test_copilot_report_offline_and_with_llm():
    risk = RiskModel(_train())
    bm = BM25(chunk_corpus(load_corpus()))
    row = _row(torque_nm=60.0, tool_wear_min=220)
    offline = Copilot(risk, bm).run(row)
    assert offline.tier == "적색"  # 과부하 규칙 위반
    md = offline.to_markdown("t")
    assert "OSF 위반" in md and "SOP-104" in md and "원문 발췌" in md

    fake = FakeProvider(responder=lambda r: "즉시 정지 후 점검한다 [SOP-104#3.2]")
    md2 = Copilot(risk, bm, fake).run(row).to_markdown()
    assert "✅ 인용 검증" in md2 or "⚠️" in md2
    assert all(c.system for c in fake.calls)


def test_tier_rules():
    risk = RiskModel(_train())
    assert risk.tier(0.0, []) == "정상"
    assert risk.tier(0.0, diagnose(_row(tool_wear_min=210))) == "황색"  # 공구 교체는 황색
    assert risk.tier(0.0, diagnose(_row(tool_wear_min=185))) == "정상"  # 주의만으로는 안 올림
    assert risk.tier(0.0, diagnose(_row(torque_nm=70.0))) == "적색"
