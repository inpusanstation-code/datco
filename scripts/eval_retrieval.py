"""RAG 검색 평가 (LLM 없이). 실행: uv run python scripts/eval_retrieval.py

결과: experiments/runs.jsonl, docs/results/retrieval_bm25.md
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

from mqc.eval.rag import mean_scores, score_retrieval
from mqc.rag.corpus import DEFAULT_CORPUS, load_corpus
from mqc.rag.qa import DEFAULT_QA, load_qa
from mqc.rag.retrieval import BM25, chunk_corpus
from mqc.tracking import Run, Tracker

OUT = Path("docs/results/retrieval_bm25.md")
KS = (1, 3, 5)


def digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    docs, qa = load_corpus(), [q for q in load_qa() if q.type != "unanswerable"]
    bm = BM25(chunk_corpus(docs))
    retrieved = {q.id: [h.chunk.cite for h in bm.search(q.question, max(KS))] for q in qa}
    data = {
        "corpus_sha": digest(list(DEFAULT_CORPUS.glob("*.md"))),
        "qa_sha": digest([DEFAULT_QA]),
        "n_questions": len(qa),
    }

    table = ["| k | hit@k | recall@k | MRR@k |", "|---|---|---|---|"]
    by_type_rows = ["| 유형 | 문항 수 | hit@5 | recall@5 |", "|---|---|---|---|"]
    for k in KS:
        m = mean_scores([score_retrieval(q.gold, retrieved[q.id], k) for q in qa])
        table.append(f"| {k} | {m['hit']:.3f} | {m['recall']:.3f} | {m['mrr']:.3f} |")
        Tracker().log(
            Run(
                name=f"rag_retrieval_bm25_k{k}",
                hypothesis="조항 단위 청크 + 바이그램 BM25 만으로 hit@5 0.8 이상 (단일 조항 질문은 0.9 이상)",
                params={
                    "retriever": "bm25",
                    "tokenizer": "korean_bigram",
                    "chunk": "section",
                    "k": k,
                    "k1": 1.5,
                    "b": 0.75,
                },
                metrics={key: round(v, 4) for key, v in m.items()},
                data=data,
                status="success",
                conclusion=f"hit@{k} {m['hit']:.3f}, recall@{k} {m['recall']:.3f}",
            )
        )
    groups = defaultdict(list)
    for q in qa:
        groups[q.type].append(score_retrieval(q.gold, retrieved[q.id], 5))
    for t, scores in groups.items():
        m = mean_scores(scores)
        by_type_rows.append(f"| {t} | {len(scores)} | {m['hit']:.3f} | {m['recall']:.3f} |")
    misses = ["| 질문 | 정답 조항 | 검색 상위 5 |", "|---|---|---|"]
    for q in qa:
        s = score_retrieval(q.gold, retrieved[q.id], 5)
        if s.recall < 1:
            misses.append(
                f"| {q.id} {q.question} | {', '.join(q.gold)} | {', '.join(retrieved[q.id])} |"
            )

    OUT.write_text(
        "# 검색 평가: BM25 (조항 청크, 한국어 바이그램)\n\n"
        "> 자동 생성: `uv run python scripts/eval_retrieval.py` · 답 없는 질문 6개는 제외\n\n"
        + "\n".join(table)
        + "\n\n## 유형별 (k=5)\n\n"
        + "\n".join(by_type_rows)
        + "\n\n## 정답 조항을 다 못 찾은 질문 (k=5)\n\n"
        + "\n".join(misses)
        + "\n",
        encoding="utf-8",
    )
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
