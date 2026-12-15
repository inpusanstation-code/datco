"""README 결과표 숫자가 실험 기록과 어긋나지 않는지 확인 (손으로 옮겨 적은 숫자 검사)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = {  # README 표의 모델 이름 → 실험 이름
    "IsolationForest (비지도)": "d3_isolation_forest",
    "로지스틱 회귀": "d3_logistic_regression",
    "그래디언트 부스팅": "d4_gradient_boosting_raw",
    "**그래디언트 부스팅 + 물리 변수**": "d4_gradient_boosting_physics",
    "(참고) 물리 규칙 = 데이터 생성 규칙": "d3_physics_rule",
}


def test_readme_numbers_match_runs():
    runs = {}
    for line in (ROOT / "experiments/runs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            runs[r["name"]] = r["metrics"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for label, name in ROWS.items():
        row = next(ln for ln in readme.splitlines() if ln.startswith(f"| {label} |"))
        got = [float(x) for x in re.findall(r"\d\.\d{3}", row)]
        want = [
            runs[name]["pr_auc"],
            runs[name]["recall_at_budget"],
            runs[name + "_timeblock"]["pr_auc"],
        ]
        assert got == [round(w, 3) for w in want], label
