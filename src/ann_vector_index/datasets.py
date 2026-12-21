"""Dataset loaders for the benchmark harness.

Standard evaluation uses the **ANN-Benchmarks** HDF5 suites (Aumuller et al.),
which ship ``train`` / ``test`` / ``neighbors`` ground-truth in one file. These
are downloaded out-of-band (see README/Makefile) -- we never fetch at import.

The default path here is a fully synthetic Gaussian-cluster generator so the
test suite is hermetic (no network, no big downloads) while still exercising the
real recall/latency code path.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Canonical suites (name -> metric). Downloaded from the ann-benchmarks project.
ANN_BENCHMARK_SUITES: dict[str, str] = {
    "glove-100-angular": "cosine",
    "glove-25-angular": "cosine",
    "sift-128-euclidean": "l2",
    "mnist-784-euclidean": "l2",
    "nytimes-256-angular": "cosine",
}


def synthetic_clusters(
    n: int, dim: int, *, n_clusters: int = 16, seed: int = 0, spread: float = 1.0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=4.0, size=(n_clusters, dim)).astype(np.float32)
    labels = rng.integers(0, n_clusters, size=n)
    noise = rng.normal(scale=spread, size=(n, dim)).astype(np.float32)
    return (centers[labels] + noise).astype(np.float32)


def train_test_split(x: np.ndarray, test_size: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    test = x[perm[:test_size]]
    train = x[perm[test_size:]]
    return train, test


def load_hdf5(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    """Load an ANN-Benchmarks file. Requires h5py (optional dependency)."""
    try:
        import h5py  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only when h5py present
        raise RuntimeError("h5py not installed; `pip install h5py` to load HDF5 suites") from exc
    import h5py

    with h5py.File(str(path), "r") as f:
        return {key: np.asarray(f[key]) for key in ("train", "test", "neighbors", "distances")}


def default_data_dir() -> Path:
    return Path(os.getenv("ANNIDX_DATA_DIR", "./data"))
