"""Segmented write path: fresh writes are immediately visible, seals publish
immutable segments, deletes compact them, and concurrent readers never observe a
torn structure."""

from __future__ import annotations

import threading

import numpy as np

from ann_vector_index import SegmentedVectorIndex, synthetic_clusters


def test_growing_writes_are_immediately_searchable():
    train = synthetic_clusters(50, 8, seed=0)
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=1000)
    ids = idx.add(train)
    res, _ = idx.search(train[0:1], 3)
    assert int(res[0][0]) == int(ids[0])  # self is nearest


def test_add_past_threshold_auto_seals():
    train = synthetic_clusters(60, 8, seed=1)
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=20)
    idx.add(train)
    st = idx.stats()
    assert st["sealed_segments"] >= 1
    assert st["growing_vectors"] < 20


def test_seal_compacts_tombstoned_rows():
    train = synthetic_clusters(40, 8, seed=2)
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=1000)
    ids = idx.add(train)
    idx.delete(ids[:5].tolist())
    idx.seal()
    st = idx.stats()
    assert st["sealed_vectors"] == 35  # 40 written, 5 tombstones compacted away


def test_search_still_returns_k_across_sealed_and_growing():
    train = synthetic_clusters(80, 8, seed=3)
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=40)
    idx.add(train[:60])
    idx.add(train[60:])
    res, dist = idx.search(train[0:1], 5)
    valid = res[0][res[0] >= 0]
    assert len(valid) == 5


def test_concurrent_readers_while_writer_seals():
    train = synthetic_clusters(120, 8, seed=4)
    idx = SegmentedVectorIndex(8, "l2", "flat", flush_threshold=15)
    errors: list[BaseException] = []

    def reader():
        try:
            for _ in range(20):
                q = train[:1]
                idx.search(q, 5)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    readers = [threading.Thread(target=reader) for _ in range(4)]
    for t in readers:
        t.start()
    idx.add(train)
    idx.seal()
    for t in readers:
        t.join()
    assert not errors
    assert idx.stats()["sealed_vectors"] + idx.stats()["growing_vectors"] == 120


def test_hnsw_segment_seal_end_to_end():
    train = synthetic_clusters(80, 12, seed=5)
    idx = SegmentedVectorIndex(12, "l2", "hnsw", flush_threshold=40,
                               params={"m": 6, "ef_construction": 30, "ef_search": 40})
    ids = idx.add(train)
    res, _ = idx.search(train[0:1], 1)
    assert res[0][0] in set(int(x) for x in ids)
