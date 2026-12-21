# Architecture

This document is the design record for the pieces that are *hard* in an ANN
index: the graph-construction heuristic, the neighbour-selection rule, product
quantization subspace assignment and ADC, the mmap persistence format, the
concurrent segmented write path, delete/tombstone handling, and the sharded
routing design. It complements `docs/evaluation-plan.md` (how we prove it works).

## 1. Component map

```
                 HTTP (FastAPI)
                      |
          SegmentedVectorIndex  <- write path + concurrent readers
           /            \            
   growing (brute)   [SealedSegment]*  <- immutable ANN engines
                          |
          engine in { BruteForceIndex, HNSWIndex, IVFIndex(flat|pq) }
                          |
          persistence.save/load  -> mmap .npy blobs + manifest.json
          ShardedIndex           -> cluster routing across SealedSegments
```

`VectorIndex` is the batch build/persist façade used by the benchmark and unit
tests; `SegmentedVectorIndex` is the online serving object used by the API. Both
share the same engines, `Metric` abstraction, `Tombstones`, and `persistence`
format, so a sealed segment built online can be flushed to disk and reloaded
read-only by another process.

## 2. Metric abstraction

All engines rank by "smaller is better". `l2` returns squared Euclidean (monotonic
in Euclidean, cheaper because no sqrt); `cosine` L2-normalises on ingest and
returns `1 - cos`; `dot` negates the inner product. One `Metric` object is shared
by every engine so recall curves are directly comparable to FAISS under the same
distance semantics.

## 3. HNSW

**Layer assignment.** `level = floor(-ln(U) * mL)` with `mL = 1/ln(M)` — the
geometric distribution from the paper keeps expected per-node degree bounded and
gives `O(log n)` layers.

**Construction (per node).**
1. Greedy descent from the current entry point through every layer above the
   node's level with beam width 1.
2. On each layer `<= min(level, top)`, run `search_layer` with beam
   `efConstruction`, select neighbours, add bidirectional edges, and set the
   entry point for the next layer to the found frontier.

**Neighbour-selection rule (the differentiator).** We implement Algorithm 4
(the relative-nearest-neighbour heuristic), not "closest M". Given candidate
`c`, we keep it only if `dist(c, q) < dist(c, e)` for every already-selected
neighbour `e`; otherwise `c` is pruned because some closer `e` "explains" it.
Backfilling from the pruned set only when the budget is unmet (`keepPruned`)
preserves recall. This is what stops the graph degenerating into redundant
cliques in high dimension. To make this fast in pure Python we precompute the
candidate x candidate distance matrix once per call instead of per pair.

**Degrees.** Layer 0 cap is `2M`, upper layers `M`. Enforced in `_connect` with a
shrink step that re-runs the heuristic when a node overflows.

**Search.** Descent with beam 1, then layer-0 beam search with `ef = max(k,
efSearch)`; `ef` is the accuracy/latency dial. Reachability on layer 0 is asserted
by test (`test_graph_is_reachable_from_entry_point`) — a navigable graph must be
one connected component for beam search to find distant neighbours.

## 4. IVF + Product Quantization

**Coarse quantiser.** Global k-means (k-means++ seeding, Lloyd iterations) yields
`nlist` centroids; each vector is appended to its nearest cell's inverted list.
`nprobe` is the recall dial: scan more cells -> higher recall, higher latency.
Scanning all cells reproduces exact search (verified in tests).

**Subspace assignment.** PQ splits `D` dims into `m` *contiguous equal-width*
subspaces of `ds = D/m`. Equal-width tiling keeps the ADC lookup table rectangular
and vectorises to a single fancy-index + reduce. A learned axis permutation
(OPQ) is a documented stretch goal, not the default, because the gain is data
dependent and it complicates the mmap format.

**ADC.** For query `q` we build an `m x ksub` table of per-subspace squared
distances to every centroid. The approximate distance to a stored code is
`sum_j table[j, code_j]` — reconstructed vectors are never materialised. The whole
candidate list is scored as `table[np.arange(m), codes].sum(1)`.

**Residual / re-rank.** With `store_raw=True` we keep the raw vectors and re-rank
the ADC top candidates exactly, trading memory for accuracy. With
`store_raw=False` the index is genuinely compressed (`m` bytes/vector) and this is
where the memory-footprint curve gets interesting.

## 5. mmap persistence (zero-copy reload)

Format on disk:

```
<root>/manifest.json          # magic, version, meta, per-array {dtype, shape, bytes, mappable}
<root>/arrays/<name>.npy      # each engine array: vectors, codebooks, csr_<layer>_{indptr,nbrs}, inv_flat, ...
```

On load, arrays above `mmap_threshold_bytes` are opened with
`np.load(..., mmap_mode="r")`. The OS maps the file read-only into the page
cache; a reload therefore does **not** copy the graph into the heap, and multiple
reader processes share the same physical pages. This is the zero-copy property.
Small control arrays are loaded eagerly. `HNSWIndex.from_arrays` rebuilds
per-node adjacency from the CSR blocks and recomputes stored norms.

## 6. Concurrent readers + incremental write segments (LSM-style)

Serving vector DBs cannot block queries while an expensive index is rebuilt. We
use one mutable **growing segment** searched brute-force (so writes are always
immediately visible) plus an append-only list of immutable **sealed segments**:

- `add` takes the write lock only to append to the growing buffer.
- At `flush_threshold`, `seal` runs under the write lock: it drops tombstoned
  rows (compaction), builds the ANN engine over survivors, and appends the new
  `SealedSegment`.
- `search` takes the **shared read lock** only to snapshot the sealed list and a
  copy of the growing vectors, then does the (slow) distance work outside any
  lock. Because sealed segments are never mutated after publication, no reader
  ever sees a torn structure.

The `ReadWriteLock` is writer-preferring to bound write latency under read load.

## 7. Deletes / tombstones

Graph and inverted-list structures are expensive to mutate in place, so deletes
are logical: the external id enters a shared `Tombstones` set and is filtered at
merge time (overfetch `k + |tombstones|` so filtering still yields `k`). A seal
physically removes tombstoned rows before building the next immutable segment,
bounding wasted scan work to one segment lifetime.

## 8. Distributed design: sharding and recall-preserving routing

- **Partition by clustering, not hashing.** k-means over a training sample defines
  shard boundaries; nearby vectors colocate, so a query touches only the shards
  whose centroids it is closest to. Hashing scatters neighbours across every
  shard and forces a full scatter-gather.
- **Recall-preserving routing.** Rank shards by distance to their centroid and
  probe the `fanout` nearest. To keep end-to-end recall while reading fewer shards
  we (a) overfetch `k * oversample` per probed shard before the global merge and
  (b) deepen each probed shard's internal beam (`ef`/`nprobe`) by a compensation
  factor. The net effect is that recall@10 stays within a small epsilon of a full
  single-graph search even when `fanout < nshards`; the sweep in the evaluation
  plan measures that epsilon.
- **Global merge.** Each shard emits `(external_id, distance)` in a shared metric;
  a k-way merge yields the true global top-k. Distances MUST use one metric across
  shards or the merge is invalid.
- **Operational shape.** A coordinator holds only centroids + routing state; each
  shard is an independent Docker container serving an mmap-reloaded immutable
  segment plus a small growing buffer. Rebalancing = re-seal the moved range into
  a new shard and repoint routing.

## 9. What we deliberately do NOT rebuild

- Full ACID transactional metadata, WAL, or Raft replication.
- Multi-tenancy, RBAC, and a query planner.
- Disk-based graph engines (DiskANN/Vamana) with beam-cached SSD reads.
- On-disk ANN beyond the mmap reload described above.

Use a managed index (pgvector / OpenSearch-k-NN / a cloud vector DB) instead of
this project when you need durability, replication, and operational SLAs rather
than algorithmic control. See README "When NOT to use this".
