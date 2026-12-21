"""Benchmark primitives: recall metric, latency timing, and a small curve sweep."""

from __future__ import annotations

import numpy as np

from ann_vector_index import ground_truth, run_curve, synthetic_clusters, topk_recall


def test_topk_recall_is_one_for_identical_sets():
    gt = np.array([[0, 1, 2], [3, 4, 5]])
    assert topk_recall(gt, gt, 3) == 1.0


def test_topk_recall_zero_for_disjoint_sets():
    gt = np.array([[0, 1, 2]])
    pred = np.array([[9, 8, 7]])
    assert topk_recall(gt, pred, 3) == 0.0


def test_topk_recall_handles_padding_negative_ids():
    gt = np.array([[0, 1, 2, 3]])
    pred = np.array([[0, -1, -1, -1]])
    assert abs(topk_recall(gt, pred, 4) - 0.25) < 1e-9


def test_run_curve_produces_one_row_per_param_value():
    train = synthetic_clusters(150, 8, seed=0)
    queries = synthetic_clusters(10, 8, seed=1)
    gt = ground_truth(train, queries, 5, "l2")
    rows = run_curve(train, queries, gt, kind="flat", metric="l2", k=5, param="nprobe", values=[1])
    assert len(rows) == 1
    assert rows[0].recall >= 0.999
    assert rows[0].mean_ms >= 0.0
    assert rows[0].memory_bytes > 0
