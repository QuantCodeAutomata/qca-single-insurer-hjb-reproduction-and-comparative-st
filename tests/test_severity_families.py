"""Tests for src/severity_families.py.

Covers TemperedParetoFamily, LognormalFamily, WeibullFamily,
create_severity_family, and match_q95.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from severity_families import (
    TemperedParetoFamily,
    LognormalFamily,
    WeibullFamily,
    create_severity_family,
    match_q95,
)
from params import BenchmarkParams


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def bp():
    return BenchmarkParams()


@pytest.fixture(scope='module')
def tp_family(bp):
    """TemperedParetoFamily built from BenchmarkParams explicit fields."""
    return TemperedParetoFamily(
        alpha=bp.alpha, z_min=bp.z_min, tau_J=bp.tau_J, lambda_nu=bp.lambda_J
    )


@pytest.fixture(scope='module')
def q95_target(tp_family):
    """Baseline 95th conditional percentile (anchor for cross-family matching)."""
    return tp_family.ppf(0.95)


@pytest.fixture(scope='module')
def lambda_nu_baseline(bp, tp_family):
    """Total Lévy intensity from the baseline tempered Pareto family."""
    return float(tp_family._total_mass)


@pytest.fixture(scope='module')
def z_grid():
    return np.linspace(0.05, 10.0, 200)


@pytest.fixture(scope='module')
def rng():
    return np.random.default_rng(42)


# ---------------------------------------------------------------------------
# TemperedParetoFamily
# ---------------------------------------------------------------------------

class TestTemperedParetoFamily:

    def test_pdf_positive(self, tp_family, z_grid):
        vals = tp_family.pdf(z_grid)
        assert np.all(vals > 0), "PDF must be strictly positive on support"

    def test_pdf_shape(self, tp_family, z_grid):
        vals = tp_family.pdf(z_grid)
        assert vals.shape == z_grid.shape

    def test_cdf_bounds(self, tp_family, z_grid):
        vals = tp_family.cdf(z_grid)
        assert np.all(vals >= 0.0) and np.all(vals <= 1.0 + 1e-10), \
            "CDF must lie in [0,1]"

    def test_cdf_monotone(self, tp_family, z_grid):
        vals = tp_family.cdf(z_grid)
        diffs = np.diff(vals)
        assert np.all(diffs >= -1e-10), "CDF must be non-decreasing"

    def test_ppf_is_inverse_of_cdf(self, tp_family, bp):
        q = 0.95
        z_q = tp_family.ppf(q)
        assert z_q > bp.z_min, "95th percentile must exceed z_min"
        cdf_at_ppf = tp_family.cdf(np.array([z_q]))
        assert abs(cdf_at_ppf[0] - q) < 1e-3, \
            f"CDF(ppf(0.95)) should be ≈0.95, got {cdf_at_ppf[0]:.6f}"

    def test_sample_shape(self, tp_family, rng):
        draws = tp_family.sample(1000, rng)
        assert draws.shape == (1000,)

    def test_sample_above_zmin(self, tp_family, bp, rng):
        draws = tp_family.sample(500, rng)
        assert np.all(draws >= bp.z_min - 1e-10), "All samples must be >= z_min"

    def test_sample_no_nans(self, tp_family, rng):
        draws = tp_family.sample(200, rng)
        assert np.all(np.isfinite(draws))

    def test_quadrature_weights_positive(self, tp_family, z_grid):
        w = tp_family.quadrature_weights(z_grid)
        assert np.all(w > 0), "Lévy quadrature weights must be positive"

    def test_compute_moments_positive(self, tp_family, z_grid):
        moments = tp_family.compute_moments([1, 2, 3], z_grid)
        for p, val in moments.items():
            assert val > 0, f"A_{p} must be positive"
            assert np.isfinite(val), f"A_{p} must be finite"


# ---------------------------------------------------------------------------
# LognormalFamily
# ---------------------------------------------------------------------------

class TestLognormalFamily:

    @pytest.fixture(scope='class')
    def family(self, q95_target, lambda_nu_baseline):
        return LognormalFamily(sigma_ln=1.0, q95_target=q95_target,
                               lambda_nu=lambda_nu_baseline)

    def test_pdf_positive(self, family, z_grid):
        z = z_grid[z_grid > 0]
        vals = family.pdf(z)
        assert np.all(vals > 0)

    def test_pdf_shape(self, family, z_grid):
        z = z_grid[z_grid > 0]
        assert family.pdf(z).shape == z.shape

    def test_cdf_bounds(self, family, z_grid):
        z = z_grid[z_grid > 0]
        vals = family.cdf(z)
        assert np.all(vals >= 0.0) and np.all(vals <= 1.0 + 1e-10)

    def test_ppf_matches_q95_target(self, family):
        """ppf(0.95) should match the calibrated 95th percentile target."""
        q95_actual = family.ppf(0.95)
        assert abs(q95_actual - family.q95_target) < 1e-6, \
            f"ppf(0.95)={q95_actual:.6f} vs target={family.q95_target:.6f}"

    def test_sample_positive(self, family, rng):
        draws = family.sample(300, rng)
        assert np.all(draws > 0)
        assert np.all(np.isfinite(draws))

    def test_quadrature_weights_positive(self, family, z_grid):
        z = z_grid[z_grid > 0]
        w = family.quadrature_weights(z)
        assert np.all(w > 0)

    def test_compute_moments_positive(self, family, z_grid):
        z = np.linspace(0.001, 20.0, 300)
        moments = family.compute_moments([1, 2], z)
        for p, v in moments.items():
            assert v > 0 and np.isfinite(v)


# ---------------------------------------------------------------------------
# WeibullFamily
# ---------------------------------------------------------------------------

class TestWeibullFamily:

    @pytest.fixture(scope='class')
    def family(self, q95_target, lambda_nu_baseline):
        return WeibullFamily(k=0.8, q95_target=q95_target,
                             lambda_nu=lambda_nu_baseline)

    def test_pdf_positive(self, family, z_grid):
        z = z_grid[z_grid > 0]
        vals = family.pdf(z)
        assert np.all(vals > 0)

    def test_cdf_bounds(self, family, z_grid):
        z = z_grid[z_grid > 0]
        vals = family.cdf(z)
        assert np.all(vals >= 0.0) and np.all(vals <= 1.0 + 1e-10)

    def test_ppf_matches_q95_target(self, family):
        q95_actual = family.ppf(0.95)
        assert abs(q95_actual - family.q95_target) < 1e-6, \
            f"ppf(0.95)={q95_actual:.6f} vs target={family.q95_target:.6f}"

    def test_sample_positive(self, family, rng):
        draws = family.sample(300, rng)
        assert np.all(draws > 0)
        assert np.all(np.isfinite(draws))

    def test_shape_k_attribute(self, family):
        """Weibull family must expose k < 1 for a heavy-tailed configuration."""
        assert hasattr(family, 'k'), "WeibullFamily must expose attribute 'k'"
        assert family.k < 1.0, "k < 1 makes the Weibull heavy-tailed vs exponential"

    def test_quadrature_weights_positive(self, family, z_grid):
        z = z_grid[z_grid > 0]
        w = family.quadrature_weights(z)
        assert np.all(w > 0)


# ---------------------------------------------------------------------------
# create_severity_family factory
# ---------------------------------------------------------------------------

class TestCreateSeverityFamily:
    """create_severity_family takes a dict of family-specific kwargs."""

    def test_tempered_pareto_type(self, bp):
        params = dict(alpha=bp.alpha, z_min=bp.z_min, tau_J=bp.tau_J,
                      lambda_nu=bp.lambda_J)
        fam = create_severity_family('tempered_pareto', params)
        assert isinstance(fam, TemperedParetoFamily)

    def test_lognormal_type(self, q95_target, lambda_nu_baseline):
        params = dict(sigma_ln=1.0)
        fam = create_severity_family('lognormal', params,
                                     q95_target=q95_target,
                                     lambda_nu=lambda_nu_baseline)
        assert isinstance(fam, LognormalFamily)

    def test_weibull_type(self, q95_target, lambda_nu_baseline):
        params = dict(k=0.8)
        fam = create_severity_family('weibull', params,
                                     q95_target=q95_target,
                                     lambda_nu=lambda_nu_baseline)
        assert isinstance(fam, WeibullFamily)

    def test_invalid_family_raises(self):
        with pytest.raises((ValueError, KeyError)):
            create_severity_family('levy_stable', {})


# ---------------------------------------------------------------------------
# match_q95 helper – returns the 95th conditional percentile as a float
# ---------------------------------------------------------------------------

class TestMatchQ95:
    """match_q95(baseline_family) returns the q95 as a float."""

    def test_returns_float(self, tp_family):
        q95 = match_q95(tp_family)
        assert isinstance(q95, float)

    def test_returns_positive(self, tp_family):
        q95 = match_q95(tp_family)
        assert q95 > 0

    def test_consistent_with_ppf(self, tp_family):
        """match_q95 result should be close to the analytic ppf(0.95)."""
        q95_match = match_q95(tp_family)
        q95_ppf   = tp_family.ppf(0.95)
        rel_err = abs(q95_match - q95_ppf) / (1.0 + abs(q95_ppf))
        assert rel_err < 0.01, \
            f"match_q95={q95_match:.4f} vs ppf(0.95)={q95_ppf:.4f} (rel={rel_err:.4f})"

    def test_lognormal_calibrated_from_match_q95(self, tp_family, lambda_nu_baseline):
        """Use match_q95 result to calibrate LognormalFamily; ppf check should pass."""
        q95 = match_q95(tp_family)
        fam = LognormalFamily(sigma_ln=1.0, q95_target=q95,
                              lambda_nu=lambda_nu_baseline)
        assert abs(fam.ppf(0.95) - q95) < 1e-5

    def test_weibull_calibrated_from_match_q95(self, tp_family, lambda_nu_baseline):
        q95 = match_q95(tp_family)
        fam = WeibullFamily(k=0.8, q95_target=q95, lambda_nu=lambda_nu_baseline)
        assert abs(fam.ppf(0.95) - q95) < 1e-5
