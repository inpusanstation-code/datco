"""명령줄 도구. 예: `uv run mqc ask "안녕"` (provider 는 MQC_LLM_PROVIDER 로 선택)"""

from __future__ import annotations

import argparse
import sys

from mqc.llm import LLMError, LLMRequest, Message, get_provider


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mqc")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="LLM 에 한 번 질문 (provider 연결 확인용)")
    ask.add_argument("question")
    ask.add_argument("--provider")
    ask.add_argument("--model")
    rag = sub.add_parser("rag", help="제조 문서 RAG")
    rag_sub = rag.add_subparsers(dest="rag_cmd", required=True)
    r_ask = rag_sub.add_parser("ask", help="문서를 찾아 인용과 함께 답하기")
    r_ask.add_argument("question")
    r_ask.add_argument("--k", type=int, default=5)
    r_ask.add_argument("--provider")
    r_ask.add_argument("--model")
    r_search = rag_sub.add_parser("search", help="검색만 (LLM 없이)")
    r_search.add_argument("query")
    r_search.add_argument("--k", type=int, default=5)
    cp = sub.add_parser("copilot", help="이상 탐지 → 문서 근거 → 조치 보고서")
    cp.add_argument("--udi", type=int, required=True, help="AI4I 데이터의 행 번호(UDI)")
    cp.add_argument("--provider", help="LLM provider. 'none' 이면 LLM 없이 근거 발췌만")
    cp.add_argument("--model")
    cp.add_argument("--out", help="보고서를 저장할 .md 경로")
    args = p.parse_args(argv)

    if args.cmd == "copilot":
        _copilot(args)
        return

    if args.cmd == "rag":
        _rag(args)
        return

    if args.cmd == "ask":
        try:
            llm = get_provider(args.provider, args.model)
            r = llm.generate(LLMRequest(messages=[Message("user", args.question)]))
        except LLMError as e:  # 긴 traceback 대신 원인과 해결법만 보여 준다
            sys.exit(f"오류: {e}")
        print(r.text)
        print(
            f"\n[{r.provider}/{r.model}] in={r.usage.input_tokens} "
            f"out={r.usage.output_tokens} {r.latency_s:.2f}s stop={r.stop_reason}"
        )


if __name__ == "__main__":
    main()


def _rag(args: argparse.Namespace) -> None:
    from mqc.rag.answer import RagPipeline
    from mqc.rag.corpus import load_corpus
    from mqc.rag.retrieval import BM25, chunk_corpus

    retriever = BM25(chunk_corpus(load_corpus()))
    if args.rag_cmd == "search":
        for i, h in enumerate(retriever.search(args.query, args.k), 1):
            print(
                f"{i}. [{h.chunk.cite}] {h.chunk.doc_title} / {h.chunk.section_title}"
                f"  (점수 {h.score:.2f})"
            )
        return
    try:
        llm = get_provider(args.provider, args.model)
        ans = RagPipeline(retriever, llm, k=args.k).ask(args.question)
    except LLMError as e:
        sys.exit(f"오류: {e}")
    print(ans.text)
    print("\n[찾은 근거] " + ", ".join(ans.retrieved))
    if ans.invalid_citations:
        print("[경고] 검색 결과에 없는 인용: " + ", ".join(ans.invalid_citations))
    if ans.llm:
        r = ans.llm
        print(
            f"[{r.provider}/{r.model}] in={r.usage.input_tokens} out={r.usage.output_tokens} "
            f"{r.latency_s:.2f}s"
        )


def _copilot(args: argparse.Namespace) -> None:
    from pathlib import Path

    from mqc.copilot import Copilot, RiskModel
    from mqc.data import ai4i
    from mqc.rag.corpus import load_corpus
    from mqc.rag.retrieval import BM25, chunk_corpus

    df = ai4i.load()
    if args.udi not in set(df["udi"]):
        sys.exit(f"오류: UDI {args.udi} 가 없습니다 (1~{len(df)})")
    row = df[df["udi"] == args.udi].iloc[0]
    # 보고서 대상 행은 학습에서 빼서, 모델이 답을 외운 상태가 되지 않게 한다
    risk = RiskModel(df[df["udi"] != args.udi])
    try:
        llm = None if args.provider == "none" else get_provider(args.provider, args.model)
    except LLMError as e:
        sys.exit(f"오류: {e}")
    report = Copilot(risk, BM25(chunk_corpus(load_corpus())), llm).run(row)
    text = report.to_markdown(title=f"UDI {args.udi}")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
