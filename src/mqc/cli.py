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
    args = p.parse_args(argv)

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
