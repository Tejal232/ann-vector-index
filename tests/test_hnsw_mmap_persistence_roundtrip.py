"""mmap-backed persistence: heavy arrays reload as memory-mapped views and a
reloaded index returns byte-identical results to the in-memory one.

Windows keeps a lock on a file while a ``np.memmap`` referencing it is alive, so
each test drops its references and runs GC before the on-disk dir is removed
(ignore_errors guards against a lingering handle; the dir is git-ignored too).
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ann_vector_index import VectorIndex
from ann_vector_index.persistence import load_index

TMP = Path(__file__).resolve().parents[1] / "_tmp_persist"


def _cleanup(*objs):
    for o in objs:
        del o
    gc.collect()
    shutil.rmtree(TMP, ignore_errors=True)


@pytest.fixture(autouse=True)
def _fresh_dir():
    shutil.rmtree(TMP, ignore_errors=True)
    yield
    _cleanup()


def test_heavy_arrays_reload_as_memmap(tiny_corpus):
    train, _ = tiny_corpus
    idx = VectorIndex(dim=8, metric="l2", kind="hnsw", m=6, ef_construction=40)
    idx.build(train)
    idx.save(TMP, mmap_threshold_bytes=0)
    arrays, meta = load_index(TMP, use_mmap=True)
    assert isinstance(arrays["vectors"], np.memmap)
    assert isinstance(arrays["csr_0_nbrs"], np.memmap)
    assert meta["kind"] == "hnsw"


def test_reloaded_index_returns_identical_results(tiny_corpus):
    train, queries = tiny_corpus
    idx = VectorIndex(dim=8, metric="l2", kind="hnsw", m=6, ef_construction=40)
    idx.build(train)
    before, _ = idx.search(queries, 5, ef=64)
    idx.save(TMP, mmap_threshold_bytes=0)
    reloaded = VectorIndex.load(TMP)
    after, _ = reloaded.search(queries, 5, ef=64)
    assert np.array_equal(before, after)


def test_manifest_records_dtype_and_shape(tiny_corpus):
    train, _ = tiny_corpus
    idx = VectorIndex(dim=8, metric="l2", kind="hnsw", m=6, ef_construction=30)
    idx.build(train)
    idx.save(TMP)
    data = json.loads((TMP / "manifest.json").read_text())
    vec = data["arrays"]["vectors"]
    assert vec["dtype"] == "float32"
    assert vec["shape"] == [len(train), 8]
    assert vec["mappable"] is True


def test_load_without_mmap_eagerly_closes_files(tiny_corpus):
    train, queries = tiny_corpus
    idx = VectorIndex(dim=8, metric="l2", kind="hnsw", m=6, ef_construction=30)
    idx.build(train)
    idx.save(TMP, mmap_threshold_bytes=0)
    arrays, _ = load_index(TMP, use_mmap=False)
    assert not isinstance(arrays["vectors"], np.memmap)
    reloaded = VectorIndex.load(TMP, use_mmap=False)
    a, _ = reloaded.search(queries, 3, ef=32)
    b, _ = idx.search(queries, 3, ef=32)
    assert np.array_equal(a, b)
