"""CLI: ``python -m ann_vector_index.bench_cli`` runs a synthetic benchmark.

Usage:
    python -m ann_vector_index.bench_cli --n 5000 --dim 32 --queries 100 --k 10
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .bench import report
from .datasets import synthetic_clusters


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ANN recall/latency/memory report")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--queries", type=int, default=50)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--metric", default="l2")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    train = synthetic_clusters(args.n, args.dim, seed=args.seed)
    queries = synthetic_clusters(args.queries, args.dim, seed=args.seed + 1)
    _ = rng
    rows = report(train, queries, k=args.k, metric=args.metric)
    print(json.dumps([r.__dict__ for r in rows], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
