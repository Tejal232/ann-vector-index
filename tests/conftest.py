"""Shared fixtures. HNSW construction is pure-Python and non-trivial in cost, so
heavy objects are built once per session and reused read-only across tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ann_vector_index import VectorIndex, ground_truth, synthetic_clusters  # noqa: E402


@pytest.fixture(scope="session")
def cluster_data():
    train = synthetic_clusters(350, 16, seed=0, n_clusters=10)
    queries = synthetic_clusters(40, 16, seed=7, n_clusters=10)
    gt = ground_truth(train, queries, 10, "l2")
    return train, queries, gt


@pytest.fixture(scope="session")
def hnsw_index(cluster_data):
    train, _, _ = cluster_data
    idx = VectorIndex(dim=16, metric="l2", kind="hnsw", m=8, ef_construction=50, ef_search=64)
    idx.build(train)
    return idx


@pytest.fixture
def tiny_corpus():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(80, 8)).astype(np.float32)
    queries = rng.normal(size=(12, 8)).astype(np.float32)
    return train, queries
