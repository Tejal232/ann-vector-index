"""HTTP serving layer over the segmented index."""

from __future__ import annotations

import numpy as np
import pytest

from ann_vector_index.api import create_app
from ann_vector_index.config import Settings
from ann_vector_index.segments import SegmentedVectorIndex

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client():
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=100,
                               params={})
    app = create_app(index=idx, settings=Settings(dim=8, metric="l2", kind="flat"))
    return TestClient(app)


def test_health_reports_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_add_then_search_roundtrip(client):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(30, 8)).astype(np.float32)
    r = client.post("/vectors", json={"vectors": vecs.tolist()})
    assert r.status_code == 200
    ids = r.json()["ids"]
    assert len(ids) == 30
    s = client.post("/search", json={"query": vecs[0].tolist(), "k": 3})
    hits = s.json()["hits"]
    assert hits[0]["id"] == ids[0]


def test_delete_removes_from_results(client):
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(20, 8)).astype(np.float32)
    ids = client.post("/vectors", json={"vectors": vecs.tolist()}).json()["ids"]
    target = ids[4]
    r = client.request("DELETE", "/vectors", json={"ids": [target]})
    assert r.status_code == 200
    hits = client.post("/search", json={"query": vecs[4].tolist(), "k": 5}).json()["hits"]
    assert target not in [h["id"] for h in hits]


def test_rejects_bad_dimension(client):
    r = client.post("/vectors", json={"vectors": [[1.0, 2.0]]})
    assert r.status_code == 400
