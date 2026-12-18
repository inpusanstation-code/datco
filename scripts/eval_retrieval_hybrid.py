"""검색 방식 비교: BM25 / LSA 벡터 / 하이브리드(RRF). LLM·인터넷 없이 실행.

실행: uv run python scripts/eval_retrieval_hybrid.py → runs.jsonl, docs/results/retrieval_hybrid.md
설정(LSA 64차원, RRF c=60, 후보 20개)은 결과를 보기 전에 정했고, 평가 질문으로 조정하지 않았다.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from mqc.eval.rag import mean_scores, score_retrieval
from mqc.rag.corpus import DEFAULT_CORPUS, load_corpus
from mqc.rag.dense import (
    HybridRetriever,
    LSAEncoder,
    SentenceTransformerEncoder,
    VectorRetriever,
)
from mqc.rag.qa import DEFAULT_QA, load_qa
from mqc.rag.retrieval import BM25, chunk_corpus
from mqc.tracking import Run, Tracker

OUT = Path("docs/results/retrieval_hybrid.md")


def digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--embed-model", help="예: intfloat/multilingual-e5-small (Dan PC, --extra embed)"
    )
    args = ap.parse_args(argv)
    chunks = chunk_corpus(load_corpus())
    qa = [q for q in load_qa() if q.type != "unanswerable"]
    bm = BM25(chunks)
    # LSA는 '문서'로만 학습한다 (평가 질문을 보면 커닝)
    vec = VectorRetriever(chunks, LSAEncoder([c.indexed_text for c in chunks]))
    systems = {"bm25": bm, "lsa": vec, "hybrid_rrf": HybridRetriever(bm, vec)}
    if args.embed_model:
        st = SentenceTransformerEncoder(args.embed_model)
        emb = VectorRetriever(chunks, st.documents(), st.queries())
        systems |= {"embed": emb, "hybrid_embed_rrf": HybridRetriever(bm, emb)}
    data = {
        "corpus_sha": digest(list(DEFAULT_CORPUS.glob("*.md"))),
        "qa_sha": digest([DEFAULT_QA]),
        "n_questions": len(qa),
    }

    rows = ["| 방식 | hit@5 | recall@5 | MRR | 여러 조항 질문 recall@5 |", "|---|---|---|---|---|"]
    for name, system in systems.items():
        got = {q.id: [h.chunk.cite for h in system.search(q.question, 5)] for q in qa}
        m = mean_scores([score_retrieval(q.gold, got[q.id], 5) for q in qa])
        by_type = defaultdict(list)
        for q in qa:
            by_type[q.type].append(score_retrieval(q.gold, got[q.id], 5))
        multi = mean_scores(by_type["multi"])["recall"]
        rows.append(
            f"| {name} | {m['hit']:.3f} | {m['recall']:.3f} | {m['mrr']:.3f} | {multi:.3f} |"
        )
        if name == "bm25":
            continue  # 기준선은 D6에 이미 기록됨
        Tracker().log(
            Run(
                name=f"rag_retrieval_{name}_k5",
                hypothesis="의미 벡터(LSA)를 BM25와 합치면 여러 조항 질문 recall@5가 0.583보다 오른다",
                params={
                    "retriever": name,
                    "lsa_dim": 64,
                    "ngram": "char_wb 2-4",
                    "rrf_c": 60,
                    "depth": 20,
                    "k": 5,
                },
                metrics={**{k: round(v, 4) for k, v in m.items()}, "multi_recall": round(multi, 4)},
                data=data,
                status="success",
                conclusion=f"hit@5 {m['hit']:.3f}, recall@5 {m['recall']:.3f}, multi {multi:.3f}",
            )
        )
    out = OUT if not args.embed_model else OUT.with_name("retrieval_embed.md")
    out.write_text(
        "# 검색 방식 비교: BM25 / LSA / 하이브리드\n\n"
        "> 자동 생성: `uv run python scripts/eval_retrieval_hybrid.py` · 답 있는 질문 41개, k=5\n\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
