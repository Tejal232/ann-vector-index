"""The construction heuristic and layered graph must obey degree caps and stay
reachable -- the engineering invariants that separate a real HNSW from a
nearest-M kNN graph."""

from __future__ import annotations

import collections

import numpy as np

from ann_vector_index import HNSWIndex, synthetic_clusters


def _engine(train):
    eng = HNSWIndex(dim=train.shape[1], metric="l2", m=8, ef_construction=50)
    eng.add(train)
    return eng


def test_layer0_degree_respects_double_m_cap():
    train = synthetic_clusters(200, 12, seed=5)
    eng = _engine(train)
    m0 = 2 * eng.m
    for node in range(len(eng)):
        assert len(eng._neighbours_at(node, 0)) <= m0


def test_upper_layer_degree_respects_m_cap():
    train = synthetic_clusters(200, 12, seed=5)
    eng = _engine(train)
    for node in range(len(eng)):
        for lc in range(1, len(eng._links[node])):
            assert len(eng._neighbours_at(node, lc)) <= eng.m


def test_graph_is_reachable_from_entry_point():
    train = synthetic_clusters(200, 12, seed=5)
    eng = _engine(train)
    seen = set()
    dq = collections.deque([eng._entry])
    while dq:
        c = dq.popleft()
        if c in seen:
            continue
        seen.add(c)
        dq.extend(eng._neighbours_at(c, 0))
    # a navigable layer-0 graph should reach essentially every node
    assert len(seen) >= 0.95 * len(train)


def test_hierarchy_has_multiple_layers():
    train = synthetic_clusters(300, 16, seed=6)
    eng = _engine(train)
    assert eng._top_layer >= 1


def test_heuristic_drops_redundant_candidate():
    # Collinear points a=(0,0), b=(1,0), c=(2,0). For query a, candidate c is
    # closer to already-selected b than to a, so the relative-nearest-neighbour
    # rule (paper Alg. 4) must reject c when the budget is tight.
    eng = HNSWIndex(dim=2, metric="l2", m=1, ef_construction=8)
    eng.add(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], np.float32))
    q = eng._vectors[0]
    candidates = [(1.0, 1), (2.0, 2)]  # (dist-to-q, node)
    selected = eng._select_neighbours_heuristic(q, candidates, m_max=1)
    assert selected == [1]
    assert 2 not in selected
