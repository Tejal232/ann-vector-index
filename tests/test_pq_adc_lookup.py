"""PQ: codes are uint8 m-bytes/vector, subspace assignment tiles the dims, and
the ADC distance approximates the true squared L2."""

from __future__ import annotations

import numpy as np
import pytest

from ann_vector_index import ProductQuantizer, synthetic_clusters
from ann_vector_index.distances import sq_l2_centroids
from ann_vector_index.errors import InvalidParameterError


def test_pq_rejects_indivisible_dim():
    with pytest.raises(InvalidParameterError):
        ProductQuantizer(dim=13, m=4)


def test_pq_codes_are_m_bytes_per_vector():
    x = synthetic_clusters(400, 16, seed=0)
    pq = ProductQuantizer(16, m=8).fit(x)
    codes = pq.encode(x)
    assert codes.shape == (len(x), 8)
    assert codes.dtype == np.uint8
    # codes occupy exactly m bytes/vector -> 8 bytes here
    assert codes.nbytes == len(x) * 8


def test_adc_distance_approximates_true_l2():
    x = synthetic_clusters(600, 16, seed=1, n_clusters=8)
    pq = ProductQuantizer(16, m=4).fit(x)
    codes = pq.encode(x)
    q = x[50:51]
    table = pq.build_adc_table(q)
    approx = pq.adc_distances(table, codes)
    true = sq_l2_centroids(q, x)[0]
    # relative error of ADC vs true sq-L2 should stay modest
    rel = np.abs(approx - true) / (true + 1.0)
    assert np.median(rel) < 0.25


def test_subspace_codebooks_have_equal_width():
    x = synthetic_clusters(300, 24, seed=2)
    pq = ProductQuantizer(24, m=6).fit(x)
    assert pq.ds == 4
    assert pq.codebooks.shape == (6, pq.effective_ksub, 4)
