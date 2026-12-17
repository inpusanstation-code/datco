# 검색 방식 비교: BM25 / LSA / 하이브리드

> 자동 생성: `uv run python scripts/eval_retrieval_hybrid.py` · 답 있는 질문 41개, k=5

| 방식 | hit@5 | recall@5 | MRR | 여러 조항 질문 recall@5 |
|---|---|---|---|---|
| bm25 | 0.976 | 0.919 | 0.898 | 0.583 |
| lsa | 1.000 | 0.878 | 0.828 | 0.625 |
| hybrid_rrf | 1.000 | 0.915 | 0.875 | 0.688 |
