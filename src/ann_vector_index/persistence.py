"""mmap-backed persistence for zero-copy reload.

Every engine serialises to a dict of NumPy arrays. We write each array with
``np.save`` and a JSON manifest, then reload the heavy blobs with
``np.load(..., mmap_mode="r")`` so the OS page-caches them read-only and the
process never copies a graph into the heap -- multiple reader processes can
share the same physical pages. Small arrays (codebooks, centroids) are loaded
eagerly; ``mmap_threshold`` decides which are memory-mapped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .errors import PersistenceError

_MAGIC = "annvec"
_VERSION = 1


def save_index(
    path: str | os.PathLike[str],
    arrays: dict[str, np.ndarray],
    meta: dict,
    *,
    mmap_threshold_bytes: int = 1 << 20,
) -> None:
    root = Path(path)
    (root / "arrays").mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        fname = f"{name}.npy"
        np.save(root / "arrays" / fname, arr, allow_pickle=False)
        manifest[name] = {
            "file": fname,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "bytes": int(arr.nbytes),
            "mappable": bool(arr.nbytes >= mmap_threshold_bytes and arr.ndim >= 1),
        }
    (root / "manifest.json").write_text(
        json.dumps({"magic": _MAGIC, "version": _VERSION, "meta": meta, "arrays": manifest}, indent=2)
    )


def load_manifest(path: str | os.PathLike[str]) -> dict:
    root = Path(path)
    data = json.loads((root / "manifest.json").read_text())
    if data.get("magic") != _MAGIC:
        raise PersistenceError(f"not an annvec index: {path}")
    return data


def load_index(
    path: str | os.PathLike[str], *, use_mmap: bool = True
) -> tuple[dict[str, np.ndarray], dict]:
    root = Path(path)
    data = load_manifest(path)
    arrays: dict[str, np.ndarray] = {}
    for name, info in data["arrays"].items():
        f = root / "arrays" / info["file"]
        if use_mmap and info["mappable"]:
            arrays[name] = np.load(f, mmap_mode="r", allow_pickle=False)
        else:
            arrays[name] = np.load(f, allow_pickle=False)
    return arrays, data["meta"]
