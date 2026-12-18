import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_providers import latest_full_runs, table  # noqa: E402


def _run(provider, model, n, acc):
    return json.dumps(
        {
            "name": "rag_answer_eval",
            "params": {"provider": provider, "model": model},
            "metrics": {"n": n, "rule_accuracy_answerable": acc, "latency_s": 2.0},
        }
    )


def test_keeps_latest_full_run_per_provider():
    lines = [
        _run("claude-cli", "opus", 47, 0.7),
        _run("claude-cli", "opus", 3, 0.1),
        _run("claude-cli", "opus", 47, 0.8),
        _run("ollama", "qwen3:8b", 47, 0.6),
    ]
    runs = latest_full_runs(lines)
    assert set(runs) == {"claude-cli/opus", "ollama/qwen3:8b"}
    assert (
        runs["claude-cli/opus"]["metrics"]["rule_accuracy_answerable"] == 0.8
    )  # 3문항 시험은 제외
    t = table(runs)
    assert "| ollama/qwen3:8b | 0.600 |" in t and "| - |" in t  # 없는 지표는 '-'


def test_vector_retriever_uses_separate_query_encoder():
    import numpy as np

    from mqc.rag.dense import VectorRetriever
    from mqc.rag.retrieval import Chunk

    chunks = [Chunk("A#1", "d", "s", "x"), Chunk("A#2", "d", "s", "y")]
    seen = []
    VectorRetriever(
        chunks, lambda t: np.eye(2), lambda t: seen.append(t) or np.ones((1, 2))
    ).search("q")
    assert seen == [["q"]]
