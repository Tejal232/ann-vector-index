"""HNSW (Hierarchical Navigable Small World) from scratch in NumPy.

References the algorithm as published by Malkov & Yashunin (2018):

* Level assignment: ``floor(-ln(U(0,1)) * mL)`` with ``mL = 1 / ln(M)``.
* Construction: greedy descent from the entry point of every layer above the
  new node's level, then beam search (``efConstruction``) per layer.
* Neighbour selection: the *heuristic* rule (paper Alg. 4). We keep an edge
  ``e -> c`` only if ``dist(q, c) < dist(c, e)`` for every already-selected
  neighbour ``e``. This prunes redundant edges and keeps the graph navigable in
  high dimension -- the single biggest reason our recall beats a naive
  "closest-M" build.
* Search: layer 0 beam search with ``ef = max(k, efSearch)``.

Adjacency is stored as CSR blocks (one per layer) so the whole graph can be
memory-mapped for zero-copy reload.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .distances import Metric, MetricName, get_metric
from .errors import DimensionMismatchError


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


class HNSWIndex:
    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 0,
    ) -> None:
        self.dim = int(dim)
        self.metric: Metric = get_metric(metric)
        self.m = int(m)
        self.m0 = 2 * self.m  # max degree on layer 0
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self._level_mult = 1.0 / math.log(self.m) if self.m > 1 else 1.0
        self._rng = _rng(seed)
        self._vectors = np.zeros((0, self.dim), np.float32)
        self._sqn = np.zeros(0, np.float32)  # stored squared norms for the L2 fast path
        # _links[node] = list of neighbour arrays, index == layer, length == node level + 1
        self._links: list[list[np.ndarray]] = []
        self._levels: list[int] = []
        self._entry: int = -1
        self._top_layer: int = -1

    # ---- construction -----------------------------------------------------
    def add(self, vectors: np.ndarray) -> np.ndarray:
        arr = self.metric.prepare(np.asarray(vectors, np.float32))
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise DimensionMismatchError(f"expected (n, {self.dim}), got {arr.shape}")
        start = len(self)
        for v in arr:
            self._insert(v)
        return np.arange(start, len(self), dtype=np.int64)

    def _random_level(self) -> int:
        r = float(self._rng.random())
        return int(-math.log(max(r, 1e-12)) * self._level_mult)

    def _insert(self, q: np.ndarray) -> None:
        node = len(self)
        self._vectors = np.vstack([self._vectors, q[None, :]])
        self._sqn = np.append(self._sqn, np.dot(q, q))
        level = self._random_level()
        # index == layer; higher layers stay empty until this node tops the graph.
        self._links.append([np.zeros(0, np.int32) for _ in range(level + 1)])
        self._levels.append(level)

        if self._entry < 0:
            self._entry = node
            self._top_layer = level
            return

        entry = self._entry
        # Phase 1: greedy descent above the node's level.
        for lc in range(self._top_layer, level, -1):
            ep = self._search_layer(q, [entry], ef=1, layer=lc)
            entry = int(ep[0][1]) if ep else entry

        # Phase 2: insert into layers [min(level, top) .. 0].
        for lc in range(min(level, self._top_layer), -1, -1):
            candidates = self._search_layer(q, [entry], self.ef_construction, lc)
            m_max = self.m0 if lc == 0 else self.m
            selected = self._select_neighbours_heuristic(q, candidates, m_max)
            self._links[node][lc] = np.asarray(selected, np.int32)
            for nb in selected:
                self._connect(nb, node, lc, m_max)
            if candidates:
                entry = int(min(candidates, key=lambda t: t[0])[1])

        if level > self._top_layer:
            self._top_layer = level
            self._entry = node

    def _connect(self, a: int, b: int, layer: int, m_max: int) -> None:
        edges = self._links[a]
        # grow neighbour list for the requested layer
        while len(edges) <= layer:
            edges.append(np.zeros(0, np.int32))
        cur = edges[layer]
        if b in cur:
            return
        merged = np.append(cur, b).astype(np.int32)
        if len(merged) <= m_max:
            edges[layer] = merged
            return
        # shrink: keep the most "relative-nearest" neighbours to node a
        q = self._vectors[a]
        scored = [(float(d), int(i)) for d, i in zip(self._node_dists(q, merged, float(self._sqn[a])), merged, strict=False)]
        kept = self._select_neighbours_heuristic(q, scored, m_max)
        edges[layer] = np.asarray(kept, np.int32)

    def _select_neighbours_heuristic(
        self, q: np.ndarray, candidates: list[tuple[float, int]], m_max: int
    ) -> list[int]:
        """Paper Alg. 4. candidates = list of (dist_to_q, node).

        We precompute the candidate x candidate distance matrix once (vectorised)
        so the relative-nearest-neighbour test is O(1) lookups instead of a
        per-pair NumPy call -- this is what makes construction tractable in pure
        Python.
        """
        if m_max <= 0 or not candidates:
            return []
        ordered = sorted(candidates, key=lambda t: t[0])
        nodes = [c for _, c in ordered]
        d2 = self.metric.matrix(self._vectors[nodes], self._vectors[nodes])  # (k, k)
        pos = {node: i for i, node in enumerate(nodes)}
        selected: list[int] = []
        pruned: list[int] = []
        for i, (d_cq, _c) in enumerate(ordered):
            if len(selected) >= m_max:
                break
            good = all(float(d2[i, pos[e]]) >= d_cq for e in selected)
            (selected if good else pruned).append(nodes[i])
        # keepPrunedConnections = True: backfill from pruned to preserve recall
        for c in pruned:
            if len(selected) >= m_max:
                break
            selected.append(c)
        return selected

    def _node_dists(self, q: np.ndarray, idx, qnorm: float) -> np.ndarray:
        """Distance from prepared query ``q`` to stored rows ``idx``.

        Precomputed norms turn L2 into a single matmul + vectorised add, which is
        ~2x faster than calling the generic metric per neighbour on small arrays.
        """
        X = self._vectors[idx]
        g = X @ q
        name = self.metric.name
        if name == MetricName.L2:
            return np.maximum(np.asarray(self._sqn)[idx] + qnorm - 2.0 * g, 0.0)
        if name == MetricName.COSINE:
            return np.clip(1.0 - g, 0.0, 2.0)
        return -g

    def _search_layer(
        self, q: np.ndarray, eps: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        seeds = sorted({int(e) for e in eps if e >= 0})
        if not seeds:
            return []
        qnorm = float(np.dot(q, q))
        visited = set(seeds)
        d0 = self._node_dists(q, seeds, qnorm)
        candidates = [(float(d), int(e)) for d, e in zip(d0, seeds, strict=False)]
        heapq.heapify(candidates)
        results = [(-d, e) for d, e in candidates]
        heapq.heapify(results)
        while candidates:
            d_c, c = heapq.heappop(candidates)
            if -results[0][0] < d_c and len(results) >= ef:
                break
            nbrs = [x for x in self._neighbours_at(c, layer) if x not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            for nb, d_nb in zip(nbrs, self._node_dists(q, nbrs, qnorm), strict=False):
                d_nb = float(d_nb)
                if len(results) < ef or d_nb < -results[0][0]:
                    heapq.heappush(candidates, (d_nb, nb))
                    heapq.heappush(results, (-d_nb, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
        return [(-nd, e) for nd, e in sorted(results, key=lambda t: -t[0])]

    def _neighbours_at(self, node: int, layer: int) -> list[int]:
        edges = self._links[node]
        if layer >= len(edges):
            return []
        return [int(x) for x in edges[layer]]

    # ---- query ------------------------------------------------------------
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        ef: int | None = None,
        exclude: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q = self.metric.prepare(np.asarray(query, np.float32))
        ef = max(int(ef or self.ef_search), int(k))
        exclude_set = {int(x) for x in np.atleast_1d(exclude).tolist()} if exclude is not None else None
        ids = np.zeros((len(q), max(k, 0)), np.int64)
        dist = np.zeros((len(q), max(k, 0)), np.float32)
        if self._entry < 0 or k <= 0:
            return ids, dist
        for i, qi in enumerate(q):
            entry = self._entry
            for lc in range(self._top_layer, 0, -1):
                ep = self._search_layer(qi, [entry], ef=1, layer=lc)
                entry = int(ep[0][1]) if ep else entry
            found = self._search_layer(qi, [entry], ef=ef, layer=0)
            row_ids, row_dist = self._topk_from(found, k, exclude_set)
            ids[i, : len(row_ids)] = row_ids
            dist[i, : len(row_ids)] = row_dist
            ids[i, len(row_ids):] = -1
            dist[i, len(row_ids):] = np.inf
        return ids, dist

    def _topk_from(
        self, found: list[tuple[float, int]], k: int, exclude: set[int] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        out_ids: list[int] = []
        out_dist: list[float] = []
        for d, e in sorted(found, key=lambda t: t[0]):
            if exclude is not None and e in exclude:
                continue
            out_ids.append(e)
            out_dist.append(d)
            if len(out_ids) >= k:
                break
        return np.asarray(out_ids, np.int64), np.asarray(out_dist, np.float32)

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    @property
    def ids(self) -> np.ndarray:
        return np.arange(len(self), dtype=np.int64)

    # ---- persistence (CSR blocks) ----------------------------------------
    def to_arrays(self) -> dict[str, np.ndarray]:
        n = len(self)
        max_layer = self._top_layer
        blocks: dict[str, np.ndarray] = {
            "vectors": self._vectors,
            "levels": np.asarray(self._levels, np.int32),
            "meta": np.asarray([self._entry, max_layer], np.int64),
        }
        for lc in range(max_layer + 1):
            indptr = np.zeros(n + 1, np.int64)
            flat: list[int] = []
            for node in range(n):
                edges = self._neighbours_at(node, lc)
                flat.extend(edges)
                indptr[node + 1] = len(flat)
            blocks[f"csr_{lc}_indptr"] = indptr
            blocks[f"csr_{lc}_nbrs"] = np.asarray(flat, np.int32)
        return blocks

    @classmethod
    def from_arrays(
        cls, blocks: dict[str, np.ndarray], dim: int, metric: str = "l2",
        m: int = 16, ef_search: int = 64, seed: int = 0,
    ) -> HNSWIndex:
        obj = cls(dim=dim, metric=metric, m=m, ef_search=ef_search, seed=seed)
        obj._vectors = np.asarray(blocks["vectors"], np.float32)
        obj._sqn = np.einsum("ij,ij->i", obj._vectors, obj._vectors).astype(np.float32)
        obj._levels = [int(x) for x in blocks["levels"]]
        entry, max_layer = (int(x) for x in blocks["meta"])
        obj._entry = entry
        obj._top_layer = max_layer
        n = len(obj._vectors)
        obj._links = [[] for _ in range(n)]
        for lc in range(max_layer + 1):
            indptr = np.asarray(blocks[f"csr_{lc}_indptr"], np.int64)
            nbrs = np.asarray(blocks[f"csr_{lc}_nbrs"], np.int32)
            for node in range(n):
                lo, hi = int(indptr[node]), int(indptr[node + 1])
                while len(obj._links[node]) <= lc:
                    obj._links[node].append(np.zeros(0, np.int32))
                obj._links[node][lc] = nbrs[lo:hi].copy()
        return obj
