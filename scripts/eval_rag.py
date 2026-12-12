"""RAG 답변 일괄 평가 (47문항). LLM 이 필요하므로 Dan PC 에서 실행한다.

예 (PowerShell):
  $env:MQC_LLM_PROVIDER = "claude-cli"
  uv run python scripts/eval_rag.py --judge
  uv run python scripts/eval_rag.py --limit 3          # 먼저 3문항만 시험

결과:
  experiments/rag_eval/<run_id>/answers.jsonl  질문별 답·채점
  experiments/rag_eval/<run_id>/summary.md     요약
  experiments/rag_eval/<run_id>/human_labels.csv  사람 채점용 20문항 (--judge 일 때)
  experiments/runs.jsonl                       실험 기록 한 줄
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from mqc.eval.rag_answer import as_dict, llm_judge, rule_score, summarize
from mqc.llm import LLMError, get_provider
from mqc.rag.answer import RagPipeline
from mqc.rag.corpus import load_corpus, section_index
from mqc.rag.qa import load_qa
from mqc.rag.retrieval import BM25, chunk_corpus
from mqc.tracking import Run, Tracker

OUT_ROOT = Path("experiments/rag_eval")


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--judge", action="store_true", help="LLM 채점도 함께")
    p.add_argument("--judge-provider")
    p.add_argument("--judge-model")
    p.add_argument("--limit", type=int, help="앞에서 N문항만 (시험용)")
    p.add_argument("--note", default="", help="실험 메모")
    args = p.parse_args(argv)

    docs = load_corpus()
    sections = section_index(docs)
    qa = load_qa()[: args.limit] if args.limit else load_qa()
    llm = get_provider(args.provider, args.model)
    judge = (
        get_provider(args.judge_provider or args.provider, args.judge_model or args.model)
        if args.judge
        else None
    )
    pipe = RagPipeline(BM25(chunk_corpus(docs)), llm, k=args.k)

    run = Run(
        name="rag_answer_eval",
        hypothesis=(
            "BM25 k=5 + 인용 규칙 프롬프트로: 답 있는 질문 규칙 정답률 0.8 이상, "
            "답 없는 질문 6개 중 5개 이상 '모른다', 지어낸 인용 0건"
        ),
        params={
            "provider": llm.name,
            "model": llm.model,
            "k": args.k,
            "retriever": "bm25",
            "judge": judge.name + "/" + judge.model if judge else None,
            "note": args.note,
        },
    )
    out_dir = OUT_ROOT / run.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for i, item in enumerate(qa, 1):
            try:
                ans = pipe.ask(item.question)
            except LLMError as e:
                print(f"[{i}/{len(qa)}] {item.id} 실패: {e}")
                records.append({"id": item.id, "type": item.type, "error": str(e)})
                continue
            rec = {
                "id": item.id,
                "type": item.type,
                "question": item.question,
                "reference": item.answer,
                "gold": item.gold,
                "answer": ans.text,
                "retrieved": ans.retrieved,
                "citations": ans.citations,
                "rule": as_dict(rule_score(item, ans)),
                "judge": as_dict(llm_judge(item, ans, sections, judge)) if judge else None,
                "latency_s": ans.llm.latency_s if ans.llm else None,
                "tokens": [ans.llm.usage.input_tokens, ans.llm.usage.output_tokens]
                if ans.llm
                else None,
            }
            records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mark = "O" if rec["rule"]["correct"] else "X"
            print(f"[{i}/{len(qa)}] {item.id} {item.type:12} 규칙 {mark}")

    ok = [r for r in records if "error" not in r]
    failed = len(records) - len(ok)
    summary = summarize(ok) if ok else {}
    lines = [
        f"# RAG 답변 평가 {run.run_id}",
        "",
        f"- provider: {llm.name}/{llm.model}, k={args.k}",
        f"- 문항: {len(qa)} (호출 실패 {failed})",
        "",
        "| 지표 | 값 |",
        "|---|---|",
    ]
    lines += [
        f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |"
        for k, v in summary.items()
    ]
    wrong = [r for r in ok if not r["rule"]["correct"]]
    lines += ["", "## 규칙 채점에서 틀린 문항", ""]
    lines += [
        f"- **{r['id']}** ({r['type']}) {r['question']}\n  - 답: {r['answer'][:200]}" for r in wrong
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if judge and ok:
        sample = random.Random(0).sample(ok, min(20, len(ok)))
        with (out_dir / "human_labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["id", "question", "reference", "answer", "llm_correct", "human_correct(1/0)"]
            )
            for r in sample:
                w.writerow(
                    [
                        r["id"],
                        r["question"],
                        r["reference"] or "답 없음",
                        r["answer"],
                        r["judge"]["correct"],
                        "",
                    ]
                )

    run.metrics = {k: round(v, 4) for k, v in summary.items() if isinstance(v, float)}
    run.data = {"answers": str(out_dir / "answers.jsonl"), "n": len(qa), "call_failures": failed}
    run.status = "success" if ok and not failed else "failed"
    run.conclusion = (
        f"규칙 정답률 {summary.get('rule_accuracy', float('nan')):.3f}, "
        f"답없음 기권율 {summary.get('abstain_when_unanswerable', float('nan')):.3f}"
    )
    Tracker().log(run)
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))
    return out_dir


if __name__ == "__main__":
    main()
