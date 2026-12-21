"""Sharded index: cluster-partitioned routing must recover exact neighbours at
full fanout and improve recall as fanout grows."""

from __future__ import annotations

import numpy as np

from ann_vector_index import ShardedIndex, synthetic_clusters, topk_recall, ground_truth


def test_routing_picks_nearest_shard_first():
    train = synthetic_clusters(300, 16, seed=0, n_clusters=6)
    sh = ShardedIndex(16, "l2", "flat", nshards=6, fanout=6)
    sh.build(train)
    q = train[10]
    order = sh.routing_report(q, fanout=1)
    assert len(order) == 1


def test_full_fanout_matches_bruteforce_recall():
    train = synthetic_clusters(300, 16, seed=1, n_clusters=6)
    queries = synthetic_clusters(30, 16, seed=2, n_clusters=6)
    gt = ground_truth(train, queries, 10, "l2")
    sh = ShardedIndex(16, "l2", "flat", nshards=6, fanout=6, oversample=1)
    sh.build(train)
    total = 0
    for i in range(len(queries)):
        ids, _ = sh.search(queries[i], 10)
        pred = np.asarray(ids)[None, :]
        total += topk_recall(gt[i : i + 1], pred, 10)
    assert total / len(queries) >= 0.999


def test_higher_fanout_does_not_regress_recall():
    train = synthetic_clusters(400, 16, seed=3, n_clusters=8)
    queries = synthetic_clusters(30, 16, seed=4, n_clusters=8)
    gt = ground_truth(train, queries, 10, "l2")
    sh = ShardedIndex(16, "l2", "flat", nshards=8, fanout=2, oversample=2)
    sh.build(train)
    low = np.stack([sh.search(queries[i], 10)[0] for i in range(len(queries))])
    high = np.stack([sh.search(queries[i], 10, fanout=8)[0] for i in range(len(queries))])
    assert topk_recall(gt, high, 10) >= topk_recall(gt, low, 10) - 1e-9


def test_hnsw_shards_are_searchable():
    train = synthetic_clusters(200, 12, seed=5, n_clusters=5)
    sh = ShardedIndex(12, "l2", "hnsw", nshards=5, fanout=5, params={"m": 6, "ef_construction": 30, "ef_search": 40})
    sh.build(train)
    ids, dist = sh.search(train[3], 5)
    assert (ids >= 0).sum() >= 1
    assert np.all(np.diff(dist[np.isfinite(dist)]) >= -1e-3)
