"""IVF: the coarse quantiser routes to cells; more nprobe -> higher recall;
scanning every cell reproduces exact search."""

from __future__ import annotations

import numpy as np

from ann_vector_index import VectorIndex, synthetic_clusters, topk_recall, ground_truth


def test_ivfflat_full_nprobe_reproduces_exact_search():
    train = synthetic_clusters(400, 16, seed=0, n_clusters=12)
    queries = synthetic_clusters(30, 16, seed=9, n_clusters=12)
    gt = ground_truth(train, queries, 10, "l2")
    idx = VectorIndex(dim=16, metric="l2", kind="ivf", nlist=12, nprobe=12, store_raw=True)
    idx.build(train)
    pred, _ = idx.search(queries, 10, nprobe=12)
    assert topk_recall(gt, pred, 10) > 0.999


def test_ivf_more_nprobe_does_not_regress_recall():
    train = synthetic_clusters(400, 16, seed=1, n_clusters=12)
    queries = synthetic_clusters(30, 16, seed=8, n_clusters=12)
    gt = ground_truth(train, queries, 10, "l2")
    idx = VectorIndex(dim=16, metric="l2", kind="ivf", nlist=12, nprobe=1, store_raw=True)
    idx.build(train)
    low, _ = idx.search(queries, 10, nprobe=1)
    high, _ = idx.search(queries, 10, nprobe=12)
    assert topk_recall(gt, high, 10) >= topk_recall(gt, low, 10)


def test_ivfpq_compresses_but_keeps_reasonable_recall():
    train = synthetic_clusters(400, 16, seed=2, n_clusters=10)
    queries = synthetic_clusters(30, 16, seed=10, n_clusters=10)
    gt = ground_truth(train, queries, 10, "l2")
    idx = VectorIndex(dim=16, metric="l2", kind="ivfpq", nlist=12, m=4, nprobe=8, store_raw=True)
    idx.build(train)
    pred, _ = idx.search(queries, 10, nprobe=8)
    assert topk_recall(gt, pred, 10) >= 0.6
