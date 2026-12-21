"""Product Quantization from scratch.

Pipeline:
* Split ``D`` dims into ``m`` contiguous subspaces of ``ds = D / m`` dims. This
  is the *subspace assignment* -- we use fixed equal-width splits because they
  vectorise cleanly and keep ADC tables rectangular; a learned permutation
  (OPQ) is a stretch goal.
* Run k-means independently in each subspace to get a codebook of ``ksub``
  centroids (``2^nbits`` for the classic 8-bit case).
* Encode a vector as ``m`` bytes, one centroid id per subspace.
* Asymmetric Distance Computation (ADC): precompute ``m x ksub`` table of
  squared sub-distances from the *exact* query to every centroid, then the
  approximate distance to a stored code is a table lookup summed across
  subspaces. This never materialises reconstructed vectors, so the scan is a
  fancy-index + reduce over uint8 codes.
"""

from __future__ import annotations

import numpy as np

from .distances import sq_l2_centroids
from .errors import InvalidParameterError


def kmeans(x: np.ndarray, k: int, *, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Deterministic-ish Lloyd k-means with k-means++ seeding. Returns centroids."""
    x = np.asarray(x, np.float32)
    n = x.shape[0]
    k = min(int(k), n)
    rng = np.random.default_rng(seed)
    centroids = np.empty((k, x.shape[1]), np.float32)
    centroids[0] = x[rng.integers(n)]
    for j in range(1, k):
        d2 = sq_l2_centroids(x, centroids[:j]).min(axis=1)
        total = d2.sum()
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centroids[j] = x[rng.choice(n, p=probs)]
    for _ in range(iters):
        d2 = sq_l2_centroids(x, centroids)
        labels = d2.argmin(axis=1)
        new = centroids.copy()
        for c in range(k):
            mask = labels == c
            if mask.any():
                new[c] = x[mask].mean(axis=0)
        if np.allclose(new, centroids):
            centroids = new
            break
        centroids = new
    return centroids


class ProductQuantizer:
    def __init__(
        self,
        dim: int,
        m: int = 8,
        nbits: int = 8,
        *,
        kmeans_iters: int = 20,
        seed: int = 0,
    ) -> None:
        if dim % m != 0:
            raise InvalidParameterError(f"dim {dim} not divisible by m {m}")
        if nbits > 8:
            raise InvalidParameterError("nbits > 8 needs uint16 codes; out of scope")
        self.dim = int(dim)
        self.m = int(m)
        self.ds = self.dim // self.m
        self.nbits = int(nbits)
        self.ksub = 1 << nbits
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)
        self.codebooks = np.zeros((self.m, self.ksub, self.ds), np.float32)
        self.trained = False

    def fit(self, x: np.ndarray) -> ProductQuantizer:
        x = np.asarray(x, np.float32)
        ksub = min(self.ksub, x.shape[0])
        self.effective_ksub = ksub
        for j in range(self.m):
            sub = x[:, j * self.ds : (j + 1) * self.ds]
            cb = kmeans(sub, ksub, iters=self.kmeans_iters, seed=self.seed + j)
            self.codebooks[j, :ksub] = cb
        self.trained = True
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise InvalidParameterError("ProductQuantizer.fit must be called first")
        x = np.asarray(x, np.float32)
        codes = np.empty((x.shape[0], self.m), np.uint8)
        ksub = self.effective_ksub
        for j in range(self.m):
            sub = x[:, j * self.ds : (j + 1) * self.ds]
            d2 = sq_l2_centroids(sub, self.codebooks[j, :ksub])
            codes[:, j] = d2.argmin(axis=1).astype(np.uint8)
        return codes

    def build_adc_table(self, query: np.ndarray) -> np.ndarray:
        """Return ``(m, ksub)`` table of per-subspace squared distances to q."""
        q = np.asarray(query, np.float32).reshape(1, -1)
        ksub = self.effective_ksub
        table = np.empty((self.m, ksub), np.float32)
        for j in range(self.m):
            sub = q[:, j * self.ds : (j + 1) * self.ds]
            table[j] = sq_l2_centroids(sub, self.codebooks[j, :ksub]).reshape(-1)
        return table

    def adc_distances(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approx sq-L2 from the query to every code row via the ADC table."""
        # codes (n, m) uint8 -> gather table[j, codes[:, j]] summed over j
        idx = np.arange(self.m)[None, :]
        gathered = table[idx, codes.astype(np.int64)]
        return gathered.sum(axis=1, dtype=np.float32)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Serialise only the trained centroid rows.

        ``fit`` allocates ``ksub`` rows but fills ``effective_ksub`` of them, and the
        unused rows stay all-zero. Persisting them lets a reload encode a vector onto a
        placeholder centroid, which reports an exact-match distance of 0.
        """
        return {"codebooks": self.codebooks[:, : self.effective_ksub]}

    @classmethod
    def from_arrays(cls, blocks: dict[str, np.ndarray], dim: int, m: int, nbits: int = 8) -> ProductQuantizer:
        obj = cls(dim=dim, m=m, nbits=nbits)
        obj.codebooks = np.asarray(blocks["codebooks"], np.float32)
        obj.effective_ksub = int(obj.codebooks.shape[1])
        obj.trained = True
        return obj
