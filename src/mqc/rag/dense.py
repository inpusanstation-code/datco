"""벡터 검색 + 하이브리드(BM25와 합치기).

- LSAEncoder: 인터넷 없이 되는 '가벼운 의미 벡터'. 글자 조각(2~4글자) 빈도표를 SVD로 압축해,
  같이 자주 나오는 단어끼리 비슷한 방향을 갖게 만든다. 진짜 임베딩 모델의 대체가 아니라 기준선이다.
- VectorRetriever: 어떤 인코더든(LSA, 나중에 임베딩 모델) 받아서 코사인 유사도로 찾는다.
- rrf: 두 검색 결과의 '순위'만 보고 합친다 (점수 단위가 달라도 됨).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .retrieval import BM25, Chunk, Hit

Encoder = Callable[[Sequence[str]], np.ndarray]


class LSAEncoder:
    def __init__(self, texts: Sequence[str], dim: int = 64, seed: int = 0) -> None:
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        x = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(dim, x.shape[1] - 1), random_state=seed).fit(x)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.svd.transform(self.tfidf.transform(texts))


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class VectorRetriever:
    def __init__(self, chunks: list[Chunk], encode: Encoder, encode_query: Encoder | None = None):
        """encode_query: 질문을 문서와 다르게 바꿔야 하는 모델(e5 등)일 때만 따로 준다."""
        self.chunks, self.encode = chunks, encode_query or encode
        self.matrix = _normalize(np.asarray(encode([c.indexed_text for c in chunks])))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = _normalize(np.asarray(self.encode([query])))[0]
        sims = self.matrix @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [Hit(self.chunks[i], float(sims[i])) for i in order]


def rrf(rankings: list[list[Hit]], k: int = 5, c: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: 각 결과에서 r등이면 1/(c+r)점을 더한다. c=60은 원 논문 기본값."""
    score: dict[str, float] = {}
    chunk: dict[str, Chunk] = {}
    for hits in rankings:
        for r, h in enumerate(hits, 1):
            score[h.chunk.cite] = score.get(h.chunk.cite, 0.0) + 1 / (c + r)
            chunk[h.chunk.cite] = h.chunk
    order = sorted(score, key=lambda cite: -score[cite])[:k]
    return [Hit(chunk[cite], score[cite]) for cite in order]


class HybridRetriever:
    def __init__(self, bm25: BM25, vector: VectorRetriever, depth: int = 20) -> None:
        self.bm25, self.vector, self.depth = bm25, vector, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return rrf([self.bm25.search(query, self.depth), self.vector.search(query, self.depth)], k)


class SentenceTransformerEncoder:
    """진짜 임베딩 모델 (Dan PC용, `uv sync --extra embed` 필요, 처음 실행 때 모델을 내려받는다).

    e5 계열 모델은 질문 앞에 'query: ', 문서 앞에 'passage: '를 붙여야 성능이 제대로 나온다.
    """

    def __init__(self, model: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer  # 선택 의존성이라 여기서 import

        self.name = model
        self.model = SentenceTransformer(model)
        self.e5 = "e5" in model.lower()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True)

    def documents(self) -> Encoder:
        return lambda t: self([("passage: " if self.e5 else "") + x for x in t])

    def queries(self) -> Encoder:
        return lambda t: self([("query: " if self.e5 else "") + x for x in t])
