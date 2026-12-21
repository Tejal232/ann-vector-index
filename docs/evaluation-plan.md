# Evaluation Plan

Systems evaluation, not model accuracy. The questions we must answer with data:

1. Is the index *correct* (high recall) at a given latency?
2. Is it *fast* enough and *small* enough to be worth using over brute-force?
3. Is it *competitive with FAISS* on the standard suites?
4. Does the sharded router *preserve recall* while reading fewer shards?

## Datasets and ground truth

- **Primary (hermetic unit tests):** synthetic Gaussian clusters via
  `datasets.synthetic_clusters`. Ground truth is our own exact
  `BruteForceIndex` (`bench.ground_truth`), so no download and no network in CI.
- **Standard benchmark (real):** ANN-Benchmarks HDF5 suites (`glove-100-angular`,
  `sift-128-euclidean`, `mnist-784-euclidean`, `nytimes-256-angular`). Each file
  carries `train` / `test` / precomputed `neighbors` ground truth. Loaded with
  `datasets.load_hdf5` (optional `h5py`). These are the suites the public
  ann-benchmarks project (Aumuller et al.) is built on; download out-of-band
  (see Makefile `bench`), never at import.

Ground truth is always exact top-k by the same metric, so recall is measured
against a verifiable answer, not another ANN.

## Metrics

- **recall@k** (`index.topk_recall`): fraction of true top-k recovered, averaged
  over queries. Negative padding ids (`-1`) are excluded from the true set.
- **Query latency**: per-query wall time (`time.perf_counter`) over all queries;
  we report mean and p95 (ms). Warmup queries are discarded.
- **Throughput proxy**: `1000 / mean_ms` for single-threaded; the API path can be
  load-tested separately.
- **Memory footprint**: `bench.index_memory_bytes` — vectors (4*D bytes each),
  graph adjacency (4 bytes/edge), PQ codes (`m` bytes each), centroids, id maps.
  Reported next to each recall point so the recall/memory trade-off is explicit.

## Experiment matrix

| Engine  | Sweep dial     | Values            | Fixed knobs                          |
|---------|----------------|-------------------|--------------------------------------|
| flat    | (baseline)     | k=10,100          | exact ground truth                    |
| HNSW    | `ef`           | 16,32,64,128,256  | M in {8,16,32}, efConstruction in {100,200} |
| IVF     | `nprobe`       | 1,2,4,8,16,nlist  | nlist in {16,64,256}                  |
| IVF-PQ  | `nprobe`       | 4,8,16            | m in {D/2, D/4, D/8}, ksub=256        |
| Sharded | `fanout`       | 1..nshards        | nshards in {4,8}; oversample {1,2,4}  |
| FAISS   | `ef`/`nprobe`  | match ours        | optional, only under Docker           |

Each cell produces a `BenchRow(kind, param, value, recall, mean_ms, p95_ms,
memory_bytes)`. Curves are the recall-vs-latency and recall-vs-memory plots that
mirror the ann-benchmarks visualisation.

## Success targets (pass/fail gates)

These are targets, not claims; the CI job prints real numbers.

- Correctness floor: on cluster data, HNSW recall@10 >= 0.90 at `ef=64`; IVF full
  `nprobe` reproduces exact (recall 1.0); monotonic — higher `ef`/`nprobe` never
  regresses recall.
- Speed: at recall@10 >= 0.95 on `glove-100-angular` (10k base), HNSW must be >=
  5x faster than brute-force; PQ must shrink the vector payload to <= 1/8 of
  float32 at recall@10 >= 0.7.
- Parity: within the same recall band, our HNSW should be the same order of
  magnitude as FAISS (we optimise for clarity/zero-deps, not to beat a C++ SIMD
  build on raw QPS).
- Sharding: full fanout recovers exact top-k; recall@10 at `fanout = nshards/2`
  stays within 0.02 of full fanout (the routing-compensation epsilon).

## Error analysis

- **Recall regressions**: dump failing queries (ground truth hit in a shard/cell we
  did not probe) to separate *routing loss* (didn't look there) from *beam loss*
  (looked but didn't reach). Drives whether to raise `nprobe`/`fanout` or
  `efConstruction`.
- **PQ drift**: compare ADC estimate to true sq-L2 per subspace; high variance
  concentrates in subspaces with non-uniform spread -> motivates the OPQ stretch
  goal.
- **Tail latency**: p95 vs mean gap flags segments with heavy tombstone bloat
  (overfetch cost) -> triggers compaction pressure tuning.
- **Edge cases tested**: empty shards, all-tombstoned segment (seal yields 0),
  indivisible `dim % m`, query dim mismatch, concurrent seal while reading.

## Reproduce

```
make test          # hermetic suite (NumPy only), prints pass/skip counts
make cov           # coverage report (pytest --cov lives here, not in addopts)
make bench         # synthetic recall/latency/memory JSON report
# real suites + FAISS, inside Docker:
make faiss         # installs faiss-cpu, runs comparison curve
```
