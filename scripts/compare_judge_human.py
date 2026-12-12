"""LLM 채점 vs 사람 채점 비교. human_labels.csv 의 마지막 칸을 1/0 으로 채운 뒤 실행:
uv run python scripts/compare_judge_human.py experiments/rag_eval/<run_id>/human_labels.csv
"""

import csv
import sys

from mqc.eval.rag_answer import compare_with_human

path = sys.argv[1]
with open(path, encoding="utf-8-sig") as f:
    rows = [r for r in csv.DictReader(f) if r["human_correct(1/0)"].strip() in {"0", "1"}]
pairs = [(r["llm_correct"] == "True", r["human_correct(1/0)"].strip() == "1") for r in rows]
res = compare_with_human(pairs)
print(f"문항 {res['n']}개, 일치율 {res['agreement']:.2f}, 코언 카파 {res['kappa']:.2f}")
print("카파 0.8 이상: 거의 완전 일치 / 0.6~0.8: 상당히 일치 / 0.4 미만: LLM 채점을 믿기 어려움")
