"""IVF (Inverted File) coarse quantiser, optionally with PQ codes.

* A global k-means builds ``nlist`` centroids (the coarse quantiser).
* Every vector is assigned to its nearest centroid and stored in that inverted
  list -- as raw vectors (IVFFlat, exact within a list) or as PQ codes
  (IVFPQ, compressed).
* Search probes the ``nprobe`` nearest centroid cells and scans only their
  lists. ``nprobe`` is the recall/latency dial.
* For IVFPQ we use ADC distances to rank, then re-rank the top candidates
  against the raw vectors when ``store_raw=True`` for accuracy.
"""

from __future__ import annotations

import numpy as np

from .distances import Metric, get_metric, sq_l2_centroids
from .errors import DimensionMismatchError, NotBuiltError
from .quantization import ProductQuantizer, kmeans


class IVFIndex:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int = 64,
        nprobe: int = 4,
        *,
        use_pq: bool = False,
        m: int = 8,
        store_raw: bool = True,
        kmeans_iters: int = 20,
        seed: int = 0,
    ) -> None:
        self.dim = int(dim)
        self.metric: Metric = get_metric(metric)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.use_pq = bool(use_pq)
        self.m = int(m)
        self.store_raw = bool(store_raw) or not use_pq
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)
        self.centroids = np.zeros((0, self.dim), np.float32)
        self._lists: list[list[int]] = [[] for _ in range(self.nlist)]
        self._ids: list[int] = []  # internal id -> append order
        self._vectors = np.zeros((0, self.dim), np.float32)
        self.pq: ProductQuantizer | None = None
        self._codes = np.zeros((0, self.m), np.uint8)
        self.built = False

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> np.ndarray:
        return np.arange(len(self), dtype=np.int64)

    def fit(self, x: np.ndarray) -> IVFIndex:
        x = self.metric.prepare(np.asarray(x, np.float32))
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise DimensionMismatchError(f"expected (n, {self.dim}), got {x.shape}")
        self.centroids = kmeans(x, self.nlist, iters=self.kmeans_iters, seed=self.seed)
        if self.use_pq:
            self.pq = ProductQuantizer(self.dim, m=self.m, seed=self.seed)
            self.pq.fit(x)
        self.built = True
        return self

    def add(self, x: np.ndarray) -> np.ndarray:
        if not self.built:
            self.fit(x)
        x = self.metric.prepare(np.asarray(x, np.float32))
        assign = sq_l2_centroids(x, self.centroids).argmin(axis=1)
        start = len(self)
        if self.store_raw:
            self._vectors = np.vstack([self._vectors, x])
        if self.use_pq and self.pq is not None:
            new_codes = self.pq.encode(x)
            self._codes = np.vstack([self._codes, new_codes])
        for local, cell in enumerate(assign):
            internal = start + local
            self._ids.append(internal)
            self._lists[int(cell)].append(internal)
        return np.arange(start, len(self), dtype=np.int64)

    def search(
        self, query: np.ndarray, k: int = 10, nprobe: int | None = None,
        exclude: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.built:
            raise NotBuiltError("IVF must be fit before search")
        q = self.metric.prepare(np.asarray(query, np.float32))
        nprobe = max(1, min(int(nprobe or self.nprobe), self.nlist))
        out_ids = np.full((len(q), k), -1, np.int64)
        out_dist = np.full((len(q), k), np.inf, np.float32)
        coarse = sq_l2_centroids(q, self.centroids)
        probes = np.argpartition(coarse, nprobe - 1, axis=1)[:, :nprobe]
        for row, (qi, plist) in enumerate(zip(q, probes, strict=False)):
            cand: list[int] = []
            for cell in plist:
                cand.extend(self._lists[int(cell)])
            if not cand:
                continue
            cand_arr = np.asarray(cand, np.int64)
            dist = self._rank(qi, cand_arr)
            order = np.argsort(dist)
            pairs = [(float(dist[i]), int(cand_arr[i])) for i in order]
            if exclude:
                pairs = [p for p in pairs if p[1] not in exclude]
            pairs = pairs[:k]
            n = len(pairs)
            out_ids[row, :n] = [c for _, c in pairs]
            out_dist[row, :n] = [d for d, _ in pairs]
        return out_ids, out_dist

    def _rank(self, qi: np.ndarray, cand: np.ndarray) -> np.ndarray:
        if self.use_pq and self.pq is not None and not self.store_raw:
            table = self.pq.build_adc_table(qi[None, :])
            return self.pq.adc_distances(table, self._codes[cand])
        if self.store_raw:
            return self.metric.one(qi, self._vectors[cand])
        # PQ with raw available: ADC first for candidate scoring
        assert self.pq is not None
        table = self.pq.build_adc_table(qi[None, :])
        return self.pq.adc_distances(table, self._codes[cand])

    def memory_bytes(self) -> int:
        b = self.centroids.nbytes + self._ids.__sizeof__()
        if self.use_pq:
            b += self._codes.nbytes
        if self.store_raw:
            b += self._vectors.nbytes
        return int(b)

    def to_arrays(self) -> dict[str, np.ndarray]:
        flat = np.concatenate([np.asarray(lbl, np.int64) for lbl in self._lists]) if len(self) else np.zeros(0, np.int64)
        indptr = np.zeros(self.nlist + 1, np.int64)
        for i, lbl in enumerate(self._lists):
            indptr[i + 1] = indptr[i] + len(lbl)
        out = {
            "centroids": self.centroids,
            "inv_indptr": indptr,
            "inv_flat": flat,
            "vectors": self._vectors,
            "codes": self._codes,
            "meta": np.asarray([int(self.use_pq), self.m, int(self.nlist)], np.int64),
        }
        if self.pq is not None:
            # Trained rows only: saving the zero-filled tail would let a reloaded
            # quantizer encode vectors onto placeholder centroids at distance 0.
            out["pq_codebooks"] = self.pq.codebooks[:, : self.pq.effective_ksub]
        return out
