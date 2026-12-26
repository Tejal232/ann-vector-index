"""`ef` and `nprobe` were accepted by the schema and dropped by the handler.

`SearchRequest` advertises both per-query dials (README: "ef/nprobe per-query
overrides let callers pick their recall/latency point"), but `api.search` called
`index.search(q, req.k)` and neither `SegmentedVectorIndex.search` nor
`SealedSegment.search` had a dial parameter, so the request field was discarded
three layers up from the engine that implements it. Measured on 600 clustered
vectors / 20 queries with `ef_search=8`: recall@10 was 0.8100 for every request,
ef=2 and ef=256 returning byte-identical hit lists, while the same sealed engine
searched directly gave 0.81 / 0.98 / 1.00 at ef 2 / 64 / 256.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ann_vector_index.api import create_app
from ann_vector_index.bruteforce import BruteForceIndex
from ann_vector_index.config import Settings
from ann_vector_index.datasets import synthetic_clusters
from ann_vector_index.segments import SegmentedVectorIndex

DIM, N, NQ = 16, 600, 20


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, list[set[int]]]:
    train = synthetic_clusters(N, DIM, seed=3)
    queries = synthetic_clusters(NQ, DIM, seed=4)
    bf = BruteForceIndex(DIM, "l2")
    bf.add(train)
    gt, _ = bf.search(queries, 10)
    return train, queries, [{int(v) for v in row} for row in gt]


def _client(data, kind: str, params: dict) -> TestClient:
    idx = SegmentedVectorIndex(dim=DIM, kind=kind, params=params, flush_threshold=200)
    idx.add(data[0], ids=np.arange(N))
    return TestClient(create_app(index=idx, settings=Settings(dim=DIM, kind=kind)))


def _hits(client, query, **dial) -> list[int]:
    body = {"query": [float(v) for v in query], "k": 10}
    body.update({k: v for k, v in dial.items() if v is not None})
    res = client.post("/search", json=body)
    assert res.status_code == 200, res.text
    return [h["id"] for h in res.json()["hits"]]


def _recall(client, queries, truth, **dial) -> float:
    return float(np.mean([len(set(_hits(client, q, **dial)) & t) / 10.0
                          for q, t in zip(queries, truth, strict=True)]))


def test_hnsw_ef_reaches_the_engine(data):
    train, queries, truth = data
    client = _client(data, "hnsw", {"m": 8, "ef_construction": 32, "ef_search": 8})
    assert _hits(client, queries[0], ef=2) != _hits(client, queries[0], ef=256)
    assert _recall(client, queries, truth, ef=2) == pytest.approx(0.81)
    assert _recall(client, queries, truth, ef=256) > _recall(client, queries, truth, ef=8)


def test_ivf_nprobe_reaches_the_engine(data):
    train, queries, truth = data
    client = _client(data, "ivf", {"nlist": 16, "nprobe": 1, "m": 8})
    narrow = _recall(client, queries, truth, nprobe=1)
    assert _recall(client, queries, truth, nprobe=16) > narrow


def test_a_request_without_dials_keeps_the_build_default(data):
    train, queries, truth = data
    client = _client(data, "hnsw", {"m": 8, "ef_construction": 32, "ef_search": 8})
    assert _hits(client, queries[0]) == _hits(client, queries[0], ef=8)


def test_segmented_index_takes_the_dial_directly(data):
    train = data[0]
    idx = SegmentedVectorIndex(dim=DIM, kind="hnsw",
                               params={"m": 8, "ef_construction": 32, "ef_search": 8},
                               flush_threshold=200)
    idx.add(train, ids=np.arange(N))
    narrow = idx.search(data[1][:1], 10, ef=2)[0][0]
    wide = idx.search(data[1][:1], 10, ef=256)[0][0]
    assert {int(v) for v in narrow} != {int(v) for v in wide}


def test_flat_segment_ignores_dials_without_error(data):
    client = _client(data, "flat", {})
    ids = _hits(client, data[1][0], ef=4, nprobe=3)
    assert len(ids) == 10
