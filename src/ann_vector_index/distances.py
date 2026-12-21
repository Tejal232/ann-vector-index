"""Metrics used by the ANN engines.

All engines rank by "smaller is better", so dot-product is negated and cosine
returns ``1 - cos`` on L2-normalised inputs. Distances are computed in float32
with NumPy so the whole test suite runs without torch/faiss installed.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np

Array = np.ndarray


class MetricName(StrEnum):
    L2 = "l2"
    COSINE = "cosine"
    DOT = "dot"


def _as_2d(x: Array) -> Array:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def l2_normalise(x: Array, *, eps: float = 1e-12) -> Array:
    arr = _as_2d(x)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


class Metric:
    """Strategy object shared by every backend engine."""

    name: MetricName
    normalises: bool = False

    def prepare(self, x: Array) -> Array:
        """Return a float32, engine-ready copy of ``x``."""
        arr = _as_2d(x)
        return l2_normalise(arr) if self.normalises else arr.astype(np.float32, copy=False)

    def matrix(self, q: Array, x: Array) -> Array:
        """Pairwise distance ``(len(q), len(x))``; smaller is closer."""
        raise NotImplementedError

    def one(self, q: Array, x: Array) -> Array:
        """Distance of a single query ``q`` (d,) to many rows of ``x`` (m, d)."""
        return self.matrix(q.reshape(1, -1), x).reshape(-1)


class _L2(Metric):
    name = MetricName.L2

    def matrix(self, q: Array, x: Array) -> Array:
        q = _as_2d(q)
        x = _as_2d(x)
        qa = np.einsum("ij,ij->i", q, q)[:, None]
        xa = np.einsum("ij,ij->i", x, x)[None, :]
        # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x
        return np.maximum(qa + xa - 2.0 * (q @ x.T), 0.0)


class _Cosine(Metric):
    name = MetricName.COSINE
    normalises = True

    def matrix(self, q: Array, x: Array) -> Array:
        q = self.prepare(q)
        x = self.prepare(x)
        return np.clip(1.0 - (q @ x.T), 0.0, 2.0)


class _Dot(Metric):
    name = MetricName.DOT

    def matrix(self, q: Array, x: Array) -> Array:
        q = _as_2d(q)
        x = _as_2d(x)
        return -(q @ x.T)


_METRICS: dict[MetricName, Metric] = {
    MetricName.L2: _L2(),
    MetricName.COSINE: _Cosine(),
    MetricName.DOT: _Dot(),
}


def get_metric(name: MetricName | str) -> Metric:
    key = MetricName(name)
    return _METRICS[key]


def sq_l2_centroids(x: Array, c: Array) -> Array:
    """Squared L2 from every row of ``x`` to every row of ``c`` (PQ k-means)."""
    x = _as_2d(x)
    c = _as_2d(c)
    x2 = np.einsum("ij,ij->i", x, x)[:, None]
    c2 = np.einsum("ij,ij->i", c, c)[None, :]
    return np.maximum(x2 + c2 - 2.0 * (x @ c.T), 0.0)
