import importlib.util
import json
from pathlib import Path

from mqc.eval.rag_answer import compare_with_human, llm_judge, rule_score, summarize
from mqc.llm import FakeProvider
from mqc.rag.answer import NO_ANSWER, RagAnswer
from mqc.rag.corpus import load_corpus, section_index
from mqc.rag.qa import QAItem

ITEM = QAItem("Q1", "공구 교체 기준?", "200분", ["SOP-101#4.1"], "single", ["200"])
NOANS = QAItem("Q2", "레이저 출력?", None, [], "unanswerable", [])


def _ans(text, cites=(), invalid=(), retrieved=("SOP-101#4.1",)):
    from mqc.rag.retrieval import Chunk, Hit

    hits = [Hit(Chunk(c, "d", "s", "t"), 1.0) for c in retrieved]
    return RagAnswer("q", text, hits, list(cites), NO_ANSWER in text, list(invalid))


def test_rule_score_correct_with_right_citation():
    s = rule_score(ITEM, _ans("200분에 교체 [SOP-101#4.1]", ["SOP-101#4.1"]))
    assert s.correct and s.citation_precision == 1.0 and s.citation_recall == 1.0


def test_rule_score_wrong_number_and_number_formatting():
    assert not rule_score(ITEM, _ans("240분 [SOP-101#4.1]", ["SOP-101#4.1"])).correct
    item = QAItem("Q3", "?", "x", ["SOP-103#2"], "single", ["3,500"])
    assert rule_score(item, _ans("3500 W 이상")).correct  # 쉼표 유무는 같게 본다


def test_rule_score_unanswerable():
    assert rule_score(NOANS, _ans(NO_ANSWER)).correct
    halluc = rule_score(NOANS, _ans("출력은 5kW입니다"))
    assert not halluc.correct and not halluc.abstained


def test_llm_judge_parses_json_and_flags_garbage():
    sections = section_index(load_corpus())
    good = FakeProvider(
        responder=lambda r: '설명... {"correct": true, "faithful": false, "reason": "x"}'
    )
    j = llm_judge(ITEM, _ans("200분"), sections, good)
    assert j.correct is True and j.faithful is False and not j.parse_error
    bad = llm_judge(ITEM, _ans("200분"), sections, FakeProvider(responder=lambda r: "맞음"))
    assert bad.parse_error and bad.correct is None
    prompt = good.calls[0].messages[0].content
    assert "[참고 정답]" in prompt and "SOP-101#4.1" in prompt


def test_summarize_counts_abstain_rates():
    recs = [
        {
            "type": "single",
            "rule": rule_score(ITEM, _ans("200 [SOP-101#4.1]", ["SOP-101#4.1"])).__dict__,
        },
        {"type": "unanswerable", "rule": rule_score(NOANS, _ans("5kW")).__dict__},
    ]
    s = summarize(recs)
    assert s["rule_accuracy"] == 0.5
    assert s["abstain_when_unanswerable"] == 0.0 and s["false_abstain_when_answerable"] == 0.0


def test_compare_with_human_kappa():
    perfect = compare_with_human([(True, True), (False, False)] * 5)
    assert perfect["agreement"] == 1.0 and perfect["kappa"] == 1.0
    always_true = compare_with_human([(True, True)] * 8 + [(True, False)] * 2)
    assert always_true["agreement"] == 0.8 and always_true["kappa"] == 0.0  # 늘 '맞음'은 실력 아님


def test_eval_script_end_to_end_with_fake(tmp_path, monkeypatch):
    monkeypatch.setenv("MQC_RUNS_LOG", str(tmp_path / "runs.jsonl"))
    spec = importlib.util.spec_from_file_location("eval_rag", Path("scripts/eval_rag.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT_ROOT", tmp_path / "rag_eval")
    out = mod.main(["--provider", "fake", "--judge", "--limit", "5"])
    lines = (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and "rule" in json.loads(lines[0])
    assert (out / "summary.md").exists() and (out / "human_labels.csv").exists()
    run = json.loads((tmp_path / "runs.jsonl").read_text(encoding="utf-8"))
    assert run["name"] == "rag_answer_eval" and run["params"]["provider"] == "fake"
