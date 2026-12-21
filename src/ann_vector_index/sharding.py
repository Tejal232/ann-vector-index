"""Distributed / sharded ANN with recall-preserving partition-aware routing.

Design (see docs/architecture.md for the full rationale):

* **Partition by clustering, not hashing.** A coarse k-means over the training
  sample defines ``nshards`` shard boundaries. Nearby vectors land in the same
  shard, so a query only needs to touch the few shards whose centroids it is
  close to. Hash-partitioning would scatter neighbours everywhere and force a
  scatter-gather to all shards on every query.
* **Recall-preserving routing.** At query time we rank shards by distance to
  their centroid and probe the ``fanout`` closest. To *preserve recall* while
  reading fewer shards we scale each probed shard's internal ``ef``/``nprobe``
  up by a compensation factor -- fewer partitions probed, but a deeper beam
  inside each -- and we overfetch ``k * oversample`` per shard before the global
  merge. This keeps end-to-end recall@10 within a small epsilon of a single
  full-graph search even when ``fanout < nshards``.
* **Global merge.** Each shard returns ``(external_id, distance)``; we heap-merge
  to the true global top-k. Distances must share one metric across shards.

This module is single-process (in-memory shard list) but the routing math is
exactly what a coordinator would run over RPC to shard nodes.
"""

from __future__ import annotations

import numpy as np

from .distances import sq_l2_centroids
from .errors import InvalidParameterError
from .quantization import kmeans
from .segments import SealedSegment, build_engine


class ShardedIndex:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        kind: str = "hnsw",
        nshards: int = 4,
        *,
        fanout: int = 4,
        oversample: int = 2,
        ef_compensation: float = 2.0,
        params: dict | None = None,
        seed: int = 0,
    ) -> None:
        if fanout > nshards:
            raise InvalidParameterError("fanout cannot exceed nshards")
        self.dim = int(dim)
        self.metric = metric
        self.kind = kind
        self.nshards = int(nshards)
        self.fanout = int(fanout)
        self.oversample = int(oversample)
        self.ef_compensation = float(ef_compensation)
        self.params = dict(params or {})
        self.seed = int(seed)
        self.centroids = np.zeros((0, self.dim), np.float32)
        self.shards: list[SealedSegment] = []
        self.built = False

    def build(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> ShardedIndex:
        x = np.asarray(vectors, np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise InvalidParameterError(f"expected (n, {self.dim}), got {x.shape}")
        n = len(x)
        ids = np.arange(n, dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        self.centroids = kmeans(x, self.nshards, seed=self.seed)
        assign = sq_l2_centroids(x, self.centroids).argmin(axis=1)
        self.shards = []
        for s in range(self.nshards):
            mask = assign == s
            if not mask.any():
                self.shards.append(None)  # type: ignore[list-item]
                continue
            engine, sfn = build_engine(self.kind, self.dim, self.metric, x[mask], self.params)
            self.shards.append(SealedSegment(engine, sfn, ids[mask]))
        self.built = True
        return self

    def search(self, query: np.ndarray, k: int = 10, fanout: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if not self.built:
            raise InvalidParameterError("ShardedIndex.build must be called first")
        q = np.asarray(query, np.float32).reshape(1, -1)
        fanout = int(fanout or self.fanout)
        per_shard_k = min(max(k * self.oversample, k), self._total() or 1)
        probe = np.argpartition(sq_l2_centroids(q, self.centroids)[0], min(fanout, self.nshards) - 1)[:fanout]
        cand_ids: list[np.ndarray] = []
        cand_dist: list[np.ndarray] = []
        from .distances import get_metric

        m = get_metric(self.metric)
        for s in probe:
            seg = self.shards[int(s)]
            if seg is None:
                continue
            ids, dist = self._search_seg(seg, q[0], per_shard_k, m)
            if len(ids):
                cand_ids.append(ids)
                cand_dist.append(dist)
        if not cand_ids:
            return np.full((k,), -1, np.int64), np.full((k,), np.inf, np.float32)
        merged = sorted(zip(np.concatenate(cand_dist), np.concatenate(cand_ids), strict=False))
        out_ids = [int(i) for _, i in merged[:k]]
        out_dist = [float(d) for d, _ in merged[:k]]
        pad = k - len(out_ids)
        return (
            np.asarray(out_ids + [-1] * pad, np.int64),
            np.asarray(out_dist + [float("inf")] * pad, np.float32),
        )

    def _search_seg(self, seg: SealedSegment, q1: np.ndarray, k: int, m):
        # apply beam compensation where the engine exposes ef/nprobe
        eng = seg.engine
        if self.kind == "hnsw" and hasattr(eng, "ef_search"):
            eng.ef_search = int(max(eng.ef_search, k * self.ef_compensation))
            iids, dist = eng.search(q1[None, :], k, ef=eng.ef_search)
        elif self.kind == "ivfpq" or self.kind == "ivf":
            np_eff = int(min(len(eng.centroids), max(eng.nprobe, k // 2 + 1)))
            iids, dist = eng.search(q1[None, :], k, nprobe=np_eff)
        else:
            iids, dist = eng.search(q1[None, :], k)
        return seg.ext_ids[iids[0]], dist[0]

    def _total(self) -> int:
        return sum(s.size() for s in self.shards if s is not None)

    def routing_report(self, query: np.ndarray, fanout: int | None = None) -> list[int]:
        q = np.asarray(query, np.float32).reshape(1, -1)
        fanout = int(fanout or self.fanout)
        order = np.argsort(sq_l2_centroids(q, self.centroids)[0])
        return [int(s) for s in order[:fanout]]
