# tests/unit/test_retriever.py
import pytest
import math
from rag_memory.memory.retriever import rrf_score, apply_recency_decay, fuse_results


def test_rrf_score_higher_rank_scores_higher():
    """Rank 1 should score higher than rank 5 with same k."""
    assert rrf_score(rank=1, k=60) > rrf_score(rank=5, k=60)


def test_rrf_score_formula():
    """RRF score = 1 / (k + rank)."""
    assert abs(rrf_score(rank=1, k=60) - 1 / 61) < 1e-9
    assert abs(rrf_score(rank=3, k=60) - 1 / 63) < 1e-9


def test_recency_decay_recent_item_higher():
    """Item from today should decay less than item from 100 days ago."""
    score_today = apply_recency_decay(base_score=1.0, days_old=0)
    score_old = apply_recency_decay(base_score=1.0, days_old=100)
    assert score_today > score_old


def test_recency_decay_formula():
    """Decay = base * exp(-lambda * days), lambda=0.01."""
    score = apply_recency_decay(base_score=1.0, days_old=100)
    expected = math.exp(-0.01 * 100)
    assert abs(score - expected) < 1e-9


def test_fuse_results_combines_ranked_lists():
    """Items appearing in multiple lists should score higher."""
    vector_results = ["mem_A", "mem_B", "mem_C"]
    graph_results = ["mem_B", "mem_D", "mem_A"]
    pg_results = ["mem_A", "mem_E"]

    fused = fuse_results(
        vector_results=vector_results,
        graph_results=graph_results,
        pg_results=pg_results,
        days_old_map={"mem_A": 0, "mem_B": 5, "mem_C": 30, "mem_D": 0, "mem_E": 10},
    )

    # mem_A appears in all 3 lists → should be ranked first
    assert fused[0] == "mem_A"
    # Results should be deduplicated
    assert len(fused) == len(set(fused))


def test_fuse_results_empty_lists():
    result = fuse_results(
        vector_results=[],
        graph_results=[],
        pg_results=[],
        days_old_map={},
    )
    assert result == []
