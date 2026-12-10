from dataclasses import replace

from mqc.rag.corpus import load_corpus, parse, section_index
from mqc.rag.qa import load_qa, validate_qa

SAMPLE = """---
doc_id: T-1
title: 테스트
doc_type: 절차서
version: "1.0"
synthetic: true
---
# T-1 테스트

## 1 목적
목적 문장.

## 2 기준
### 2.1 세부
세부 문장.
"""


def test_parse_sections_and_cite():
    d = parse(SAMPLE)
    assert d.doc_id == "T-1" and d.synthetic
    assert [s.cite for s in d.sections] == ["T-1#1", "T-1#2.1"]  # 빈 상위 조항(2)은 건너뜀
    assert d.sections[1].text == "세부 문장."


def test_real_corpus_is_marked_synthetic_everywhere():
    docs = load_corpus()
    assert len(docs) >= 15
    assert all(d.synthetic for d in docs)
    assert len(section_index(docs)) >= 80


def test_qa_set_is_valid_and_balanced():
    docs, qa = load_corpus(), load_qa()
    assert validate_qa(qa, docs) == []
    assert len(qa) >= 40
    assert sum(q.type == "unanswerable" for q in qa) >= 5


def test_validator_catches_broken_items():
    docs, qa = load_corpus(), load_qa()
    single = next(q for q in qa if q.type == "single")
    bad = [
        replace(single, gold=["SOP-999#1"]),
        replace(single, id="X", keywords=["존재하지않는말"]),
    ]
    problems = validate_qa(bad, docs)
    assert any("없는 조항" in p for p in problems)
    assert any("핵심어" in p for p in problems)
