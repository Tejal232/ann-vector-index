"""Exact flat (brute-force) index. Ground-truth generator and baseline.

Chunked so a 1M-vector corpus never allocates a full ``(nq, n)`` matrix in one
shot. Pure NumPy, no external deps.
"""

from __future__ import annotations

import numpy as np

from .distances import Metric, get_metric
from .errors import DimensionMismatchError


class BruteForceIndex:
    def __init__(self, dim: int, metric: str = "l2", chunk: int = 4096) -> None:
        self.dim = int(dim)
        self.metric: Metric = get_metric(metric)
        self.chunk = int(chunk)
        self._vectors = np.zeros((0, self.dim), dtype=np.float32)

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    @property
    def ids(self) -> np.ndarray:
        return np.arange(self._vectors.shape[0], dtype=np.int64)

    def add(self, vectors: np.ndarray) -> np.ndarray:
        arr = self.metric.prepare(np.asarray(vectors, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise DimensionMismatchError(f"expected (n, {self.dim}), got {arr.shape}")
        new_ids = np.arange(len(self), len(self) + len(arr), dtype=np.int64)
        self._vectors = np.vstack([self._vectors, arr])
        return new_ids

    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k. Returns ``(ids, distances)`` shaped ``(nq, k)``."""
        q = self.metric.prepare(np.asarray(query, dtype=np.float32))
        n = len(self)
        k = max(1, min(int(k), n)) if n else 0
        if k == 0:
            return np.zeros((len(q), 0), np.int64), np.zeros((len(q), 0), np.float32)
        return self._exact_search(q, k)

    def _exact_search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self)
        ids_all = np.empty((len(q), k), np.int64)
        dist_all = np.empty((len(q), k), np.float32)
        acc_ids: list[np.ndarray] = []
        acc_dist: list[np.ndarray] = []
        for i in range(0, n, self.chunk):
            block = self._vectors[i : i + self.chunk]
            d = self.metric.matrix(q, block)
            local = np.argpartition(d, min(k, d.shape[1] - 1), axis=1)[:, :k]
            acc_ids.append(local + i)
            acc_dist.append(np.take_along_axis(d, local, axis=1))
        cand_ids = np.concatenate(acc_ids, axis=1)
        cand_dist = np.concatenate(acc_dist, axis=1)
        final = np.argpartition(cand_dist, min(k, cand_dist.shape[1] - 1), axis=1)[:, :k]
        order = np.take_along_axis(cand_dist, final, axis=1).argsort(axis=1)
        final = np.take_along_axis(final, order, axis=1)
        ids_all[:] = np.take_along_axis(cand_ids, final, axis=1)
        dist_all[:] = np.take_along_axis(cand_dist, final, axis=1)
        return ids_all, dist_all

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"vectors": self._vectors}
