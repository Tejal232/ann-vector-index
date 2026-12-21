"""A saved quantizer must reload with exactly the centroids that were trained.

``fit`` allocates ``ksub`` codebook rows but only fills ``effective_ksub`` when the
training set is smaller than the code space. The unfilled rows are all-zero, so if they
survive serialisation the reloaded encoder can place a vector on a placeholder centroid
and score it as an exact match at distance 0.
"""

from __future__ import annotations

import numpy as np

from ann_vector_index import ProductQuantizer


def _trained_on_small_set():
    rng = np.random.default_rng(7)
    x = (rng.normal(scale=0.05, size=(12, 8)) + 5.0).astype(np.float32)
    return x, ProductQuantizer(dim=8, m=2, nbits=8, seed=3).fit(x)


def test_serialised_codebook_drops_untrained_rows():
    _x, pq = _trained_on_small_set()
    assert pq.effective_ksub == 12
    assert pq.to_arrays()["codebooks"].shape[1] == pq.effective_ksub


def test_roundtrip_preserves_effective_ksub():
    _x, pq = _trained_on_small_set()
    reloaded = ProductQuantizer.from_arrays(pq.to_arrays(), dim=8, m=2, nbits=8)
    assert reloaded.effective_ksub == pq.effective_ksub


def test_roundtrip_keeps_out_of_cluster_distance_off_zero():
    """A vector far from the trained cluster is the case the padded rows corrupted."""
    _x, pq = _trained_on_small_set()
    reloaded = ProductQuantizer.from_arrays(pq.to_arrays(), dim=8, m=2, nbits=8)
    far = np.zeros((1, 8), np.float32)

    fresh = pq.adc_distances(pq.build_adc_table(far[0]), pq.encode(far))[0]
    restored = reloaded.adc_distances(reloaded.build_adc_table(far[0]), reloaded.encode(far))[0]

    assert fresh > 1.0, "the unreloaded path is expected to report a real distance"
    assert np.isclose(fresh, restored, rtol=1e-4, atol=1e-4)


def test_roundtrip_on_full_codebook_is_unchanged():
    """When the training set fills the code space, nothing should be trimmed away."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(400, 16)).astype(np.float32)
    pq = ProductQuantizer(dim=16, m=4, nbits=6, seed=5).fit(x)
    assert pq.effective_ksub == pq.ksub == 64
    reloaded = ProductQuantizer.from_arrays(pq.to_arrays(), dim=16, m=4, nbits=6)
    assert np.array_equal(pq.encode(x), reloaded.encode(x))
