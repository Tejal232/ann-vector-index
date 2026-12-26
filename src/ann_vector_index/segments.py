"""Segmented, LSM-style write path over the ANN engines.

The classic tension for a serving index is: HNSW/IVF are fast to query but
awkward to mutate under load. We resolve it the way production vector DBs do:

* One mutable **growing segment** absorbs writes and is searched brute-force so
  fresh vectors are always immediately visible.
* When it hits ``flush_threshold`` it is **sealed**: tombstoned rows are dropped
  (compaction), an immutable ANN engine is built over the survivors, and it is
  appended to the sealed list under a short write lock.
* **Readers** hold the shared read lock, grab a snapshot of the sealed list plus
  the growing vectors, search each, and merge top-k. Sealed segments are never
  mutated after publication, so no reader ever sees a torn structure.
* Deletes go through the shared :class:`Tombstones` set and are filtered at
  merge time.

This gives incremental writes + lock-free-ish concurrent reads without needing a
full rebuild, and makes the compaction/tombstone story explicit.
"""

from __future__ import annotations

import threading

import numpy as np

from .bruteforce import BruteForceIndex
from .errors import InvalidParameterError
from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .rwlock import ReadWriteLock
from .tombstones import Tombstones


def build_engine(kind: str, dim: int, metric: str, vectors: np.ndarray, params: dict):
    """Return ``(engine, search_fn)`` for a sealed segment. search_fn takes
    (engine, query[nq,dim], k, ef=, nprobe=) -> (internal_ids, dist). A per-query
    dial wins over the segment's build-time default; `None` means "use default"."""
    kind = kind.lower()
    if kind == "hnsw":
        eng = HNSWIndex(dim, metric, m=params.get("m", 16),
                        ef_construction=params.get("ef_construction", 100),
                        ef_search=params.get("ef_search", 64), seed=params.get("seed", 0))
        eng.add(vectors)

        def _s(e, q, k, ef=None, **_ignored):
            return e.search(q, k, ef=ef if ef is not None else params.get("ef"))
        return eng, _s
    if kind in ("ivf", "ivfpq"):
        eng = IVFIndex(dim, metric, nlist=params.get("nlist", 16), nprobe=params.get("nprobe", 4),
                       use_pq=(kind == "ivfpq"), m=params.get("m", 8),
                       store_raw=params.get("store_raw", True), seed=params.get("seed", 0))
        eng.fit(vectors)
        eng.add(vectors)

        def _s(e, q, k, nprobe=None, **_ignored):
            return e.search(q, k, nprobe=nprobe if nprobe is not None else params.get("nprobe"))
        return eng, _s
    if kind == "flat":
        eng = BruteForceIndex(dim, metric)
        eng.add(vectors)

        def _s(e, q, k, **_ignored):
            return e.search(q, k)
        return eng, _s
    raise InvalidParameterError(f"unknown engine kind: {kind}")


class SealedSegment:
    __slots__ = ("engine", "search_fn", "ext_ids")

    def __init__(self, engine, search_fn, ext_ids: np.ndarray) -> None:
        self.engine = engine
        self.search_fn = search_fn
        self.ext_ids = ext_ids  # internal index -> external id

    def search(self, q: np.ndarray, k: int, **dial) -> tuple[np.ndarray, np.ndarray]:
        iids, dist = self.search_fn(self.engine, q, k, **dial)
        return self.ext_ids[iids], dist

    def size(self) -> int:
        return int(len(self.ext_ids))


class SegmentedVectorIndex:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        kind: str = "hnsw",
        *,
        flush_threshold: int = 1024,
        params: dict | None = None,
    ) -> None:
        self.dim = int(dim)
        self.metric = metric
        self.kind = kind
        self.params = params or {}
        self.flush_threshold = int(flush_threshold)
        self._lock = ReadWriteLock()
        self._growing_ids: list[int] = []
        self._growing_vec: list[np.ndarray] = []
        self._sealed: list[SealedSegment] = []
        self.tombstones = Tombstones()
        self._next_ext = 0
        self._grow_lock = threading.Lock()

    # ---- write path -------------------------------------------------------
    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        arr = np.asarray(vectors, np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.dim:
            raise InvalidParameterError(f"expected dim {self.dim}, got {arr.shape[1]}")
        if ids is None:
            with self._grow_lock:
                ids = np.arange(self._next_ext, self._next_ext + len(arr), dtype=np.int64)
                self._next_ext += len(arr)
        ids = np.asarray(ids, np.int64)
        with self._lock.write():
            self._growing_ids.extend(int(x) for x in ids)
            self._growing_vec.extend([r.copy() for r in arr])
            auto = len(self._growing_ids) >= self.flush_threshold
        if auto:
            self.seal()
        return ids

    def seal(self) -> int:
        """Compact + build an immutable segment from the growing buffer."""
        with self._lock.write():
            if not self._growing_ids:
                return 0
            ids = np.asarray(self._growing_ids, np.int64)
            vec = np.asarray(self._growing_vec, np.float32)
            tomb = self.tombstones.as_set()
            keep = np.asarray([i not in tomb for i in ids.tolist()], bool)
            ids, vec = ids[keep], vec[keep]
            if len(ids) == 0:
                self._growing_ids, self._growing_vec = [], []
                return 0
            engine, sfn = build_engine(self.kind, self.dim, self.metric, vec, self.params)
            self._sealed.append(SealedSegment(engine, sfn, ids))
            self._growing_ids, self._growing_vec = [], []
            return len(ids)

    def delete(self, ids) -> int:
        return self.tombstones.add(ids)

    # ---- read path --------------------------------------------------------
    def search(self, query: np.ndarray, k: int = 10,
               ef: int | None = None, nprobe: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`ef`/`nprobe` widen or narrow the sealed segments' beam. The growing
        buffer is scanned exactly, so no dial changes what it can return."""
        q = np.asarray(query, np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        tomb = self.tombstones.as_set()
        with self._lock.read():
            sealed = list(self._sealed)
            grow_ids = list(self._growing_ids)
            grow_vec = [v.copy() for v in self._growing_vec]
        fetched = k + len(tomb)  # overfetch so tombstone filtering still yields k
        all_ids: list[np.ndarray] = []
        all_dist: list[np.ndarray] = []
        for seg in sealed:
            ids, dist = seg.search(q, fetched, ef=ef, nprobe=nprobe)
            all_ids.append(np.atleast_2d(ids))
            all_dist.append(np.atleast_2d(dist))
        if grow_ids:
            gv = np.asarray(grow_vec, np.float32)
            from .distances import get_metric

            d = get_metric(self.metric).matrix(q, gv)
            kk = min(fetched, d.shape[1])
            local = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            gi = np.asarray(grow_ids, np.int64)
            all_ids.append(np.take_along_axis(gi[None, :].repeat(len(q), 0), local, 1))
            all_dist.append(np.take_along_axis(d, local, 1))
        if not all_ids:
            return np.full((len(q), k), -1, np.int64), np.full((len(q), k), np.inf, np.float32)
        cand_ids = np.concatenate(all_ids, axis=1)
        cand_dist = np.concatenate(all_dist, axis=1)
        return _merge_topk(cand_ids, cand_dist, k, tomb)

    # ---- misc -------------------------------------------------------------
    def stats(self) -> dict:
        with self._lock.read():
            return {
                "dim": self.dim,
                "metric": self.metric,
                "kind": self.kind,
                "sealed_segments": len(self._sealed),
                "sealed_vectors": sum(s.size() for s in self._sealed),
                "growing_vectors": len(self._growing_ids),
                "tombstones": self.tombstones.count,
                "total_assigned": self._next_ext,
            }


def _merge_topk(cand_ids: np.ndarray, cand_dist: np.ndarray, k: int, tomb: set[int]):
    out_ids = np.full((len(cand_ids), k), -1, np.int64)
    out_dist = np.full((len(cand_ids), k), np.inf, np.float32)
    for row in range(len(cand_ids)):
        pairs = sorted(
            [(float(d), int(i)) for i, d in zip(cand_ids[row], cand_dist[row], strict=False) if int(i) not in tomb],
            key=lambda t: t[0],
        )
        seen: set[int] = set()
        uniq: list[tuple[float, int]] = []
        for d, i in pairs:
            if i in seen:
                continue
            seen.add(i)
            uniq.append((d, i))
            if len(uniq) >= k:
                break
        n = len(uniq)
        out_ids[row, :n] = [i for _, i in uniq]
        out_dist[row, :n] = [d for d, _ in uniq]
    return out_ids, out_dist
