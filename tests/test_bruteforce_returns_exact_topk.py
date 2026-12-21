"""Brute-force index is the exact baseline and ground-truth generator."""

from __future__ import annotations

import numpy as np

from ann_vector_index import BruteForceIndex, ground_truth, synthetic_clusters
from ann_vector_index.errors import DimensionMismatchError
import pytest


def test_bruteforce_matches_sklearn_exact_neighbours():
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError:  # pragma: no cover
        pytest.skip("sklearn not installed")
    x = synthetic_clusters(200, 8, seed=1)
    q = synthetic_clusters(15, 8, seed=2)
    bf = BruteForceIndex(8, "l2")
    bf.add(x)
    ids, dist = bf.search(q, 5)
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(x)
    ref_d, ref_i = nn.kneighbors(q)
    assert np.array_equal(ids, ref_i)
    np.testing.assert_allclose(np.sqrt(dist), ref_d, rtol=1e-3, atol=1e-3)


def test_ground_truth_is_monotonic_increasing_distance():
    x = synthetic_clusters(120, 6, seed=3)
    q = synthetic_clusters(10, 6, seed=4)
    bf = BruteForceIndex(6, "l2")
    bf.add(x)
    _, dist = bf.search(q, 8)
    assert np.all(np.diff(dist, axis=1) >= -1e-6)


def test_bruteforce_rejects_wrong_dimension():
    bf = BruteForceIndex(4, "l2")
    with pytest.raises(DimensionMismatchError):
        bf.add(np.zeros((3, 5), np.float32))


def test_ground_truth_ids_are_valid_indices(cluster_data):
    train, queries, gt = cluster_data
    assert gt.min() >= 0
    assert gt.max() < len(train)
