from mqc.eval.rag import mean_scores, score_retrieval
from mqc.llm import FakeProvider
from mqc.rag.answer import NO_ANSWER, RagPipeline, check_citations
from mqc.rag.corpus import load_corpus
from mqc.rag.retrieval import BM25, Chunk, chunk_corpus, tokenize


def test_tokenize_korean_bigrams_and_numbers():
    assert tokenize("공구를 교체") == ["공구", "구를", "교체"]
    assert tokenize("1,380 rpm") == ["1380", "rpm"]
    # 조사가 달라도 같은 바이그램이 생긴다
    assert set(tokenize("공구는")) & set(tokenize("공구를")) == {"공구"}


def test_bm25_prefers_rare_matching_terms():
    chunks = [
        Chunk("A#1", "문서", "일반", "작업자는 작업을 한다"),
        Chunk("B#1", "문서", "과부하", "과부하 한계는 11000 이다"),
    ]
    hits = BM25(chunks).search("과부하 한계", k=2)
    assert hits[0].chunk.cite == "B#1"


def test_bm25_on_real_corpus_finds_tool_change_rule():
    bm = BM25(chunk_corpus(load_corpus()))
    cites = [h.chunk.cite for h in bm.search("공구 절대 한계 마모 시간", k=3)]
    assert "SOP-101#4.2" in cites


def test_check_citations_flags_made_up_addresses():
    cites, invalid = check_citations("200분 [SOP-101#4.1]. 또 [SOP-999#1]", ["SOP-101#4.1"])
    assert cites == ["SOP-101#4.1", "SOP-999#1"] and invalid == ["SOP-999#1"]


def test_pipeline_passes_context_and_detects_abstain():
    bm = BM25(chunk_corpus(load_corpus()))
    fake = FakeProvider(responder=lambda req: "공구는 200분에 교체한다 [SOP-101#4.1]")
    ans = RagPipeline(bm, fake, k=5).ask("공구 교체 기준 시간은?")
    prompt = fake.calls[0].messages[0].content
    assert "[SOP-101#4.1]" in prompt and "[질문]" in prompt
    assert ans.citations == ["SOP-101#4.1"] and not ans.invalid_citations
    assert not ans.abstained

    shy = RagPipeline(bm, FakeProvider(responder=lambda r: NO_ANSWER), k=5).ask("레이저 출력?")
    assert shy.abstained and shy.citations == []


def test_retrieval_metrics():
    s = score_retrieval(["A", "B"], ["X", "B", "A"], k=2)
    assert (s.hit, s.recall, s.rr) == (1.0, 0.5, 0.5)
    miss = score_retrieval(["A"], ["X", "Y"], k=2)
    assert mean_scores([s, miss]) == {"hit": 0.5, "recall": 0.25, "mrr": 0.25}


def test_cli_search_runs(capsys):
    from mqc.cli import main

    main(["rag", "search", "동력 범위", "--k", "2"])
    out = capsys.readouterr().out
    assert "SOP-103#2" in out


def test_cli_ask_with_fake_provider(capsys):
    from mqc.cli import main

    main(["rag", "ask", "공구 교체 기준은?", "--provider", "fake"])
    out = capsys.readouterr().out
    assert "[찾은 근거]" in out
