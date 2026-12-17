from mqc.rag.dense import HybridRetriever, LSAEncoder, VectorRetriever, rrf
from mqc.rag.retrieval import BM25, Chunk, Hit


def _chunks():
    texts = [
        "공구 마모 교체 기준 200분",
        "열 방출 고장 냉각 점검",
        "과부하 토크 한계 점검",
        "전력 이상 정격 범위",
        "작업자 교육 일정",
    ]
    return [Chunk(f"D#{i}", "문서", f"조항{i}", t) for i, t in enumerate(texts)]


def test_rrf_rewards_items_ranked_high_in_both():
    c = _chunks()
    a = [Hit(c[0], 9), Hit(c[1], 5), Hit(c[2], 1)]
    b = [Hit(c[1], 0.9), Hit(c[3], 0.8), Hit(c[0], 0.1)]
    top = [h.chunk.cite for h in rrf([a, b], k=2)]
    assert top[0] == "D#1"  # 양쪽에서 1·2등 → 한쪽 1등(D#0, 다른 쪽 3등)보다 앞
    assert set(top) == {"D#0", "D#1"}


def test_vector_and_hybrid_find_obvious_match():
    c = _chunks()
    vec = VectorRetriever(c, LSAEncoder([x.indexed_text for x in c], dim=3))
    assert len(vec.search("공구 교체", 3)) == 3
    hyb = HybridRetriever(BM25(c), vec)
    assert hyb.search("공구 마모 교체", 1)[0].chunk.cite == "D#0"
