import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_cost import BUDGETS, cost_curve  # noqa: E402


def test_cost_curve_perfect_ranking():
    y = np.array([1] * 5 + [0] * 195)  # 고장 2.5%
    scores = np.linspace(1, 0, 200)  # 고장이 맨 위
    c = cost_curve(y, scores, ratio=10)
    i = int(np.where(BUDGETS == 0.025)[0][0])
    assert np.isclose(c[i], 5 / 200)  # 5건 점검, 놓친 것 0
    assert c.argmin() == i  # 완벽한 순위면 고장률만큼 점검이 최적
