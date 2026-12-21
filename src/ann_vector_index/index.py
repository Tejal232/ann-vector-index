"""Public single-corpus index facade: build, add, search, delete, save, load.

Wraps the concrete engines (flat / HNSW / IVF / IVFPQ) behind one API and adds
the two cross-cutting concerns every serving index needs: logical deletes
(tombstones) and mmap-backed persistence for zero-copy reload.

The concurrent, always-on write path lives in :mod:`ann_vector_index.segments`;
this class is the batch-build + persist path used by the benchmark harness and
unit tests.
"""

from __future__ import annotations

import numpy as np

from .bruteforce import BruteForceIndex
from .errors import InvalidParameterError
from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .persistence import load_index, save_index
from .tombstones import Tombstones

KINDS = ("flat", "hnsw", "ivf", "ivfpq")


class VectorIndex:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        kind: str = "hnsw",
        *,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 64,
        nlist: int = 64,
        nprobe: int = 4,
        store_raw: bool = True,
        seed: int = 0,
    ) -> None:
        if kind not in KINDS:
            raise InvalidParameterError(f"kind must be one of {KINDS}")
        self.dim = int(dim)
        self.metric = metric
        self.kind = kind
        self.cfg = {"m": m, "ef_construction": ef_construction, "ef_search": ef_search,
                        "nlist": nlist, "nprobe": nprobe, "store_raw": store_raw, "seed": seed}
        self._engine = self._new_engine()
        self.ext_ids = np.zeros(0, np.int64)  # internal index -> external id
        self.tombstones = Tombstones()
        self._next_ext = 0

    def _new_engine(self):
        c = self.cfg
        if self.kind == "hnsw":
            return HNSWIndex(self.dim, self.metric, c["m"], c["ef_construction"], c["ef_search"], c["seed"])
        if self.kind == "flat":
            return BruteForceIndex(self.dim, self.metric)
        return IVFIndex(self.dim, self.metric, c["nlist"], c["nprobe"],
                        use_pq=(self.kind == "ivfpq"), m=c["m"], store_raw=c["store_raw"], seed=c["seed"])

    def __len__(self) -> int:
        return int(len(self._engine))

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        arr = np.asarray(vectors, np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if ids is None:
            ids = np.arange(self._next_ext, self._next_ext + len(arr), dtype=np.int64)
            self._next_ext += len(arr)
        ids = np.asarray(ids, np.int64)
        internal = self._engine.add(arr)
        if isinstance(self._engine, IVFIndex) and not self._engine.built:
            self._engine.fit(arr)
            self._engine.add(arr)
        # ext_ids is positional, so engine-internal ids must line up 1:1 with them.
        if len(internal) != len(ids):
            raise ValueError(f"engine returned {len(internal)} ids for {len(ids)} vectors")
        self.ext_ids = np.concatenate([self.ext_ids, ids])
        return ids

    def build(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> VectorIndex:
        if isinstance(self._engine, IVFIndex):
            self._engine.fit(vectors)
        self.add(vectors, ids)
        return self

    def search(self, query: np.ndarray, k: int = 10, ef: int | None = None, nprobe: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query, np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        tomb = self.tombstones.as_set()
        fetched = k + len(tomb)
        if self.kind == "hnsw":
            iids, dist = self._engine.search(q, fetched, ef=ef)
        elif isinstance(self._engine, IVFIndex):
            iids, dist = self._engine.search(q, fetched, nprobe=nprobe)
        else:
            iids, dist = self._engine.search(q, fetched)
        out_ids = np.full((len(q), k), -1, np.int64)
        out_dist = np.full((len(q), k), np.inf, np.float32)
        for row in range(len(q)):
            ext = self.ext_ids[iids[row]]
            kept = [(float(d), int(e)) for e, d in zip(ext, dist[row], strict=False) if int(e) not in tomb and e >= 0]
            kept.sort(key=lambda t: t[0])
            kept = kept[:k]
            n = len(kept)
            out_ids[row, :n] = [i for _, i in kept]
            out_dist[row, :n] = [d for d, _ in kept]
        return out_ids, out_dist

    def delete(self, ids) -> int:
        return self.tombstones.add(ids)

    # ---- persistence ------------------------------------------------------
    def _arrays(self) -> dict[str, np.ndarray]:
        blocks = dict(self._engine.to_arrays())
        blocks["ext_ids"] = self.ext_ids
        return blocks

    def save(self, path, *, mmap_threshold_bytes: int = 0) -> None:
        meta = {
            "kind": self.kind, "dim": self.dim, "metric": self.metric,
            "cfg": self.cfg, "n": len(self),
            "tombstones": sorted(self.tombstones.as_set()),
            "next_ext": self._next_ext,
        }
        save_index(path, self._arrays(), meta, mmap_threshold_bytes=mmap_threshold_bytes)

    @classmethod
    def load(cls, path, *, use_mmap: bool = True) -> VectorIndex:
        arrays, meta = load_index(path, use_mmap=use_mmap)
        obj = cls(dim=meta["dim"], metric=meta["metric"], kind=meta["kind"], **meta["cfg"])
        obj._rebuild_engine(arrays, meta)
        obj.ext_ids = np.asarray(arrays["ext_ids"], np.int64)
        obj.tombstones.add(meta.get("tombstones", []))
        obj._next_ext = int(meta.get("next_ext", obj.ext_ids.max(initial=0) + 1))
        return obj

    def _rebuild_engine(self, arrays, meta) -> None:
        if self.kind == "hnsw":
            self._engine = HNSWIndex.from_arrays(
                arrays, self.dim, self.metric, m=self.cfg["m"], ef_search=self.cfg["ef_search"], seed=self.cfg["seed"])
        elif self.kind == "flat":
            eng = BruteForceIndex(self.dim, self.metric)
            eng._vectors = np.asarray(arrays["vectors"], np.float32)
            self._engine = eng
        else:
            eng = IVFIndex(self.dim, self.metric, self.cfg["nlist"], self.cfg["nprobe"],
                           use_pq=(self.kind == "ivfpq"), m=self.cfg["m"], store_raw=self.cfg["store_raw"])
            eng.centroids = np.asarray(arrays["centroids"], np.float32)
            eng._vectors = np.asarray(arrays["vectors"], np.float32)
            eng._codes = np.asarray(arrays.get("codes", np.zeros((0, self.cfg["m"]))), np.uint8)
            indptr = np.asarray(arrays["inv_indptr"], np.int64)
            flat = np.asarray(arrays["inv_flat"], np.int64)
            eng._lists = [[int(x) for x in flat[indptr[i] : indptr[i + 1]]] for i in range(len(indptr) - 1)]
            eng._ids = list(range(len(eng._vectors)))
            eng.built = True
            if self.kind == "ivfpq" and "pq_codebooks" in arrays:
                from .quantization import ProductQuantizer

                eng.pq = ProductQuantizer.from_arrays({"codebooks": np.asarray(arrays["pq_codebooks"], np.float32)}, self.dim, self.cfg["m"])
            self._engine = eng


def topk_recall(gt_ids: np.ndarray, pred_ids: np.ndarray, k: int) -> float:
    """recall@k = fraction of true top-k recovered, averaged over queries."""
    gt = np.asarray(gt_ids)
    pred = np.asarray(pred_ids)
    hits = 0
    total = 0
    for g, p in zip(gt, pred, strict=False):
        gk = {int(x) for x in g[:k] if x >= 0}
        pk = [int(x) for x in p[:k] if x >= 0]
        hits += len(gk & set(pk))
        total += len(gk)
    return hits / total if total else 0.0
