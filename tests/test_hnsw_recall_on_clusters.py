"""HNSW must reach high recall vs the exact baseline, and ef must buy accuracy."""

from __future__ import annotations

import numpy as np

from ann_vector_index import topk_recall


def test_hnsw_recall_at_10_exceeds_090_on_clusters(hnsw_index, cluster_data):
    _, queries, gt = cluster_data
    pred, _ = hnsw_index.search(queries, 10, ef=64)
    assert topk_recall(gt, pred, 10) >= 0.90


def test_hnsw_deeper_beam_does_not_decrease_recall(hnsw_index, cluster_data):
    _, queries, gt = cluster_data
    low, _ = hnsw_index.search(queries, 10, ef=16)
    high, _ = hnsw_index.search(queries, 10, ef=200)
    assert topk_recall(gt, high, 10) >= topk_recall(gt, low, 10) - 1e-9


def test_hnsw_returns_k_results_per_query(hnsw_index, cluster_data):
    _, queries, _ = cluster_data
    ids, dist = hnsw_index.search(queries, 7, ef=64)
    assert ids.shape == (len(queries), 7)
    assert np.all(dist[:, 0] <= dist[:, -1] + 1e-6)
