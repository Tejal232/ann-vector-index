"""ann-vector-index: ANN similarity infrastructure engineered from scratch.

HNSW and IVF(+Product Quantization) written against NumPy, with mmap-backed
persistence, a concurrent segmented write path, tombstone deletes and a
recall-preserving sharded router. Benchmarked on recall-vs-latency and memory
curves against brute-force (and FAISS when installed).
"""

from __future__ import annotations

__version__ = "0.1.0"

from .bench import BenchRow, ground_truth, report, run_curve
from .bruteforce import BruteForceIndex
from .config import Settings
from .datasets import ANN_BENCHMARK_SUITES, synthetic_clusters, train_test_split
from .distances import get_metric
from .hnsw import HNSWIndex
from .index import VectorIndex, topk_recall
from .ivf import IVFIndex
from .quantization import ProductQuantizer, kmeans
from .segments import SegmentedVectorIndex
from .sharding import ShardedIndex
from .tombstones import Tombstones

__all__ = [
    "__version__",
    "VectorIndex",
    "topk_recall",
    "HNSWIndex",
    "IVFIndex",
    "BruteForceIndex",
    "ProductQuantizer",
    "kmeans",
    "SegmentedVectorIndex",
    "ShardedIndex",
    "Tombstones",
    "Settings",
    "get_metric",
    "synthetic_clusters",
    "train_test_split",
    "ANN_BENCHMARK_SUITES",
    "BenchRow",
    "ground_truth",
    "run_curve",
    "report",
]
