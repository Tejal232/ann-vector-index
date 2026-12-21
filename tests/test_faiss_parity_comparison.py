"""Optional FAISS parity check. FAISS is not a hard dependency (the core is pure
NumPy) so this test SKIPS when faiss is absent -- which is the local and default
CI environment. Run ``make bench-faiss`` inside Docker to actually compare."""

from __future__ import annotations

import pytest

from ann_vector_index import ground_truth, synthetic_clusters

faiss = pytest.importorskip("faiss", reason="faiss is an optional benchmark dependency")

from ann_vector_index.bench import faiss_curve  # noqa: E402


def test_faiss_hnsw_curve_reaches_high_recall():
    train = synthetic_clusters(400, 16, seed=0)
    queries = synthetic_clusters(20, 16, seed=1)
    gt = ground_truth(train, queries, 10, "l2")
    rows = faiss_curve(train, queries, gt, k=10, metric="l2", values=[64])
    assert rows[0].recall > 0.8
