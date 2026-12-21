"""Benchmark harness: recall-vs-latency and memory-footprint curves.

For each engine we time queries against a ground-truth set produced by the
exact :class:`BruteForceIndex`, and compute recall@k. Curves are swept over the
accuracy dials (HNSW ``ef``, IVF ``nprobe``) so the recall/latency/memory
trade-off is directly comparable to FAISS on the same suites.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .bruteforce import BruteForceIndex
from .index import VectorIndex, topk_recall


@dataclass
class BenchRow:
    kind: str
    param: str
    value: int
    recall: float
    mean_ms: float
    p95_ms: float
    memory_bytes: int
    extras: dict = field(default_factory=dict)


def ground_truth(train: np.ndarray, queries: np.ndarray, k: int, metric: str = "l2") -> np.ndarray:
    bf = BruteForceIndex(train.shape[1], metric)
    bf.add(train)
    ids, _ = bf.search(queries, k)
    return ids


def measure_queries(search_fn, queries: np.ndarray, k: int, warmup: int = 3) -> tuple[float, float]:
    for i in range(min(warmup, len(queries))):
        search_fn(queries[i : i + 1], k)
    lat = []
    for i in range(len(queries)):
        t0 = time.perf_counter()
        search_fn(queries[i : i + 1], k)
        lat.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat)
    return float(arr.mean()), float(np.percentile(arr, 95))


def index_memory_bytes(idx: VectorIndex) -> int:
    eng = idx._engine
    total = int(getattr(eng, "_vectors", np.zeros(0)).nbytes)
    if hasattr(eng, "_links"):
        total += int(sum(len(np.atleast_1d(a)) for edges in eng._links for a in edges) * 4)
    if hasattr(eng, "_codes"):
        total += int(eng._codes.nbytes)
    if hasattr(eng, "centroids"):
        total += int(np.asarray(eng.centroids).nbytes)
    total += int(idx.ext_ids.nbytes)
    return total


def run_curve(
    train: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    *,
    kind: str = "hnsw",
    metric: str = "l2",
    k: int = 10,
    param: str = "ef",
    values: list[int] | None = None,
    base: dict | None = None,
) -> list[BenchRow]:
    values = values or ([64, 128, 256] if param == "ef" else [4, 8, 16])
    base = base or {}
    kw = {"metric": metric, "kind": kind}
    kw.update(dict(base.items()))
    if param == "ef":
        kw["ef_construction"] = base.get("ef_construction", 100)
    idx = VectorIndex(dim=train.shape[1], **kw)
    idx.build(train)
    mem = index_memory_bytes(idx)
    rows: list[BenchRow] = []
    for v in values:
        call_kw = {"ef": v} if param == "ef" else {"nprobe": v}
        pred, _ = idx.search(queries, k, **call_kw)
        recall = topk_recall(gt, pred, k)
        mean_ms, p95 = measure_queries(lambda q, kk, _kw=call_kw: idx.search(q, kk, **_kw), queries, k)
        rows.append(BenchRow(kind, param, int(v), recall, mean_ms, p95, mem))
    return rows


def faiss_curve(train, queries, gt, *, k=10, metric="l2", values=None):
    """Comparable FAISS curve. Raises ImportError if faiss is absent (skipped in CI)."""
    import faiss  # noqa: F401

    values = values or ([64, 128, 256])
    d = train.shape[1]
    xb = np.ascontiguousarray(train, np.float32)
    rows: list[BenchRow] = []
    for ef in values:
        index = faiss.IndexHNSWFlat(d, 16, faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 100
        index.hnsw.efSearch = ef
        index.add(xb)
        _, hit_ids = index.search(np.ascontiguousarray(queries, np.float32), k)
        mean_ms, p95 = measure_queries(lambda q, kk, _ix=index: _ix.search(np.ascontiguousarray(q, np.float32), kk), queries, k)
        rows.append(BenchRow("faiss-hnsw", "ef", int(ef), topk_recall(gt, hit_ids, k), mean_ms, p95, index.ntotal * d * 4))
    return rows


def report(train: np.ndarray, queries: np.ndarray, *, k: int = 10, metric: str = "l2") -> list[BenchRow]:
    gt = ground_truth(train, queries, k, metric)
    rows = [run_curve(train, queries, gt, kind="flat", metric=metric, k=k, values=[1], param="nprobe")[0]]
    rows += run_curve(train, queries, gt, kind="hnsw", metric=metric, k=k, param="ef", values=[32, 64, 128])
    rows += run_curve(train, queries, gt, kind="ivfpq", metric=metric, k=k, param="nprobe",
                      values=[4, 8, 16], base={"nlist": 16, "m": max(1, train.shape[1] // 8), "store_raw": False})
    return rows
