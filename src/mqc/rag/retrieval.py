"""청킹 + BM25 검색 (외부 라이브러리 없이 직접 구현).

청크(chunk) = 조항 하나. 조항은 이미 사람이 의미 단위로 나눠 둔 것이라 가장 자연스러운 조각이다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import Document, Section

TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[A-Za-z]+|[가-힣]+")


def tokenize(text: str) -> list[str]:
    """한국어용 단순 토큰화.

    한국어는 '공구를', '공구는'처럼 조사가 붙어 단어가 계속 바뀐다. 형태소 분석기 대신
    한글 덩어리를 2글자씩 겹쳐 자른다(바이그램): '공구를' → '공구', '구를'.
    '공구는' → '공구', '구는' 이라 '공구'가 겹쳐서 검색에 걸린다.
    숫자(1,380)와 영어(SOP, rpm)는 통째로 쓴다.
    """
    tokens: list[str] = []
    for m in TOKEN.finditer(text.lower()):
        w = m.group()
        if "가" <= w[0] <= "힣":
            tokens += [w] if len(w) == 1 else [w[i : i + 2] for i in range(len(w) - 1)]
        else:
            tokens.append(w.replace(",", ""))  # 1,380 과 1380 을 같게
    return tokens


@dataclass(frozen=True)
class Chunk:
    cite: str
    doc_title: str
    section_title: str
    text: str

    @property
    def indexed_text(self) -> str:
        # 조항 본문만 보면 '공구 교체 기준' 같은 제목 단어를 놓친다 → 문서·조항 제목도 같이 색인
        return f"{self.doc_title} {self.section_title} {self.text}"


def chunk_corpus(docs: list[Document]) -> list[Chunk]:
    return [_chunk(s) for d in docs for s in d.sections]


def _chunk(s: Section) -> Chunk:
    return Chunk(s.cite, s.doc_title, s.title, s.text)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class BM25:
    """BM25: '검색어가 얼마나 자주, 얼마나 드물게' 나오는지로 점수를 매긴다.

    - tf(자주): 조항 안에 검색어가 많이 나올수록 + (하지만 k1 으로 너무 많이는 안 오르게)
    - idf(드물게): 모든 문서에 나오는 흔한 말('한다')은 거의 0점, 드문 말('과부하')은 고득점
    - b: 긴 조항이 단어가 많다는 이유만으로 유리하지 않게 길이를 보정
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.indexed_text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.score(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [Hit(self.chunks[i], scores[i]) for i in order if scores[i] > 0]
