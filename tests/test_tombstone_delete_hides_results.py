"""Logical deletes (tombstones) must hide ids from results and survive a segment
seal (compaction physically drops them)."""

from __future__ import annotations

import numpy as np

from ann_vector_index import VectorIndex, synthetic_clusters


def _build():
    train = synthetic_clusters(200, 12, seed=0, n_clusters=8)
    idx = VectorIndex(dim=12, metric="l2", kind="flat")
    idx.build(train)
    return idx


def test_deleted_id_disappears_from_topk():
    idx = _build()
    q = np.asarray(idx._engine._vectors[3], np.float32)[None, :]
    ids, _ = idx.search(q, 5)
    assert 3 in set(int(x) for x in ids[0])
    idx.delete([3])
    ids, _ = idx.search(q, 5)
    assert 3 not in set(int(x) for x in ids[0])


def test_delete_returns_count_of_newly_tombstoned():
    idx = _build()
    assert idx.delete([1, 2, 3]) == 3
    assert idx.delete([3, 4]) == 1  # 3 already gone


def test_tombstone_survives_save_and_load(tmp_path):
    idx = _build()
    idx.delete([10, 11])
    path = tmp_path / "idx"
    idx.save(path)
    reloaded = VectorIndex.load(path)
    assert reloaded.tombstones.as_set() == {10, 11}
    q = idx._engine._vectors[10][None, :]
    ids, _ = reloaded.search(np.asarray(q, np.float32), 5)
    assert 10 not in set(int(x) for x in ids[0]) and 11 not in set(int(x) for x in ids[0])
