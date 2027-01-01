"""Unit tests for corrected parameter sampling (regression guard for G1-03)."""

from __future__ import annotations

import numpy as np
import pytest

from isa_mpc.uncertainty.parameter_sampling import (
    ParameterSampleSet,
    estimate_trajectory_covariance_2d,
    sample_parameter_indices,
)


def test_g1_03_sampling_reaches_last_index() -> None:
    """Original code used randint(0, len-1) which NEVER drew index len-1."""
    rng = np.random.default_rng(42)
    n_cand = 5
    idx = sample_parameter_indices(n_cand, k_sampling=500, rng=rng)
    assert int(np.min(idx)) == 0
    assert int(np.max(idx)) == n_cand - 1
    assert set(idx.tolist()) == set(range(n_cand))


def test_paired_length_validation() -> None:
    bad = ParameterSampleSet(
        k_lon_set=np.ones((4, 2)),
        k_lat_set=np.ones((3, 3)),
    )
    with pytest.raises(ValueError, match="len\\(k_lon_set\\)==len\\(k_lat_set\\)"):
        bad.validate()


def test_explicit_rng_bitwise_reproducibility_and_full_2d_covariance() -> None:
    k_lon = np.array([[0.10, 0.35], [0.25, 0.60], [0.40, 0.85], [0.55, 1.10]], dtype=np.float64)
    k_lat = np.array(
        [[0.08, 0.45, 0.55], [0.15, 0.70, 0.90], [0.25, 0.95, 1.25], [0.35, 1.20, 1.60]],
        dtype=np.float64,
    )
    pset = ParameterSampleSet(k_lon_set=k_lon, k_lat_set=k_lat)
    x0 = np.array([0.0, 20.0, 0.0, 1.875, 0.0, 0.0], dtype=np.float64)

    m1, c1 = estimate_trajectory_covariance_2d(
        x0, vx_ref=25.0, y_ref=5.625, sample_set=pset, dt=0.32, horizon_steps=15,
        k_sampling=40, rng=np.random.default_rng(2027),
    )
    m2, c2 = estimate_trajectory_covariance_2d(
        x0, vx_ref=25.0, y_ref=5.625, sample_set=pset, dt=0.32, horizon_steps=15,
        k_sampling=40, rng=np.random.default_rng(2027),
    )
    np.testing.assert_array_equal(m1, m2)
    np.testing.assert_array_equal(c1, c2)
    # Paired lon/lat sampling during speed+lane change must produce non-zero x-y off-diagonal covariance
    assert abs(float(c1[-1, 0, 1])) > 1e-6
    for t in range(c1.shape[0]):
        assert float(np.min(np.linalg.eigvalsh(c1[t]))) > 0.0
