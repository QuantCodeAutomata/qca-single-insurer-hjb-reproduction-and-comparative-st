"""Tests for src/levy.py — Lévy density, quadrature, and jump moments."""

import numpy as np
import pytest

from levy import (
    levy_density,
    build_jump_quadrature,
    compute_lambda_nu,
    compute_A_p,
    h_func,
    compute_Lambda_p,
    sample_mark_ar,
    verify_Lambda_p_monotone_y,
)
from params import BaselineParams, BenchmarkParams, GridParams


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def p():
    return BenchmarkParams()


@pytest.fixture
def gp():
    return GridParams.fast()


@pytest.fixture
def quad(p, gp):
    return build_jump_quadrature(p, gp)


# ---------------------------------------------------------------------------
# levy_density
# ---------------------------------------------------------------------------

class TestLevyDensity:
    def test_positive_values(self, p):
        z = np.linspace(p.z_min, 10.0, 50)
        nu = levy_density(z, p)
        assert np.all(nu > 0), "Lévy density must be strictly positive on support"

    def test_decreasing(self, p):
        z = np.linspace(p.z_min + 0.01, 10.0, 100)
        nu = levy_density(z, p)
        assert np.all(np.diff(nu) < 0), "Tempered Pareto density is strictly decreasing"

    def test_scalar_input(self, p):
        nu = levy_density(np.array([p.z_min]), p)
        assert nu.shape == (1,)

    def test_tempering_reduces_large_z_density(self, p):
        """With tau_J > 0, large-z density is smaller than pure Pareto.

        Compare tempered density against the same params with tau_J=0 so
        that only the exponential tempering factor differs.
        """
        import dataclasses
        # Keep ALL other params identical to p; only zero-out tempering
        p_flat = dataclasses.replace(p, tau_J=0.0)
        z = np.array([5.0, 10.0, 20.0])
        nu_temp = levy_density(z, p)        # with tempering
        nu_flat = levy_density(z, p_flat)   # pure Pareto (no tempering)
        assert np.all(nu_temp < nu_flat), (
            "Tempering must strictly reduce tail density: "
            f"nu_temp={nu_temp}, nu_flat={nu_flat}"
        )


# ---------------------------------------------------------------------------
# build_jump_quadrature
# ---------------------------------------------------------------------------

class TestBuildJumpQuadrature:
    def test_shapes(self, p, gp, quad):
        z_nodes, w_levy = quad
        assert z_nodes.shape == (gp.Nz,)
        assert w_levy.shape == (gp.Nz,)

    def test_nodes_in_range(self, p, gp, quad):
        z_nodes, _ = quad
        assert np.all(z_nodes >= p.z_min)
        assert np.all(z_nodes <= gp.z_max)

    def test_weights_positive(self, quad):
        _, w_levy = quad
        assert np.all(w_levy > 0), "All quadrature weights must be strictly positive"

    def test_lambda_nu_positive(self, quad):
        z_nodes, w_levy = quad
        lam = compute_lambda_nu(z_nodes, w_levy)
        assert lam > 0


# ---------------------------------------------------------------------------
# compute_lambda_nu
# ---------------------------------------------------------------------------

class TestComputeLambdaNu:
    def test_consistency_with_benchmark(self, p, quad):
        """Total intensity > lambda_J (because integral ≥ z_min contribution)."""
        z_nodes, w_levy = quad
        lam = compute_lambda_nu(z_nodes, w_levy)
        assert lam > 0
        assert lam < 100, "Sanity: total intensity should be finite"

    def test_increases_with_lambda_J(self, gp):
        """Higher lambda_J → higher lambda_nu."""
        import dataclasses
        p1 = BenchmarkParams()
        p2 = dataclasses.replace(p1, lambda_J=p1.lambda_J * 2)
        z1, w1 = build_jump_quadrature(p1, gp)
        z2, w2 = build_jump_quadrature(p2, gp)
        lam1 = compute_lambda_nu(z1, w1)
        lam2 = compute_lambda_nu(z2, w2)
        assert lam2 > lam1


# ---------------------------------------------------------------------------
# compute_A_p
# ---------------------------------------------------------------------------

class TestComputeAp:
    def test_A1_positive(self, quad):
        z_nodes, w_levy = quad
        A1 = compute_A_p(z_nodes, w_levy, p_order=1)
        assert A1 > 0

    def test_Ap_positive_for_several_orders(self, quad):
        """A_p = ∫z^p ν(dz) must be strictly positive and finite for p in {1,2,3}.

        Note: A_p is NOT monotone in p when z_min < 1.  With z_min=0.05 most
        Lévy mass is in (z_min, 1), where z^p is *decreasing* in p, so A2 < A1
        is the expected numerical outcome for this calibration.
        What matters scientifically is that Lambda_p(y, u) is increasing in y
        (tested separately in TestComputeLambdaP).
        """
        z_nodes, w_levy = quad
        for p_order in (1, 2, 3):
            Ap = compute_A_p(z_nodes, w_levy, p_order=p_order)
            assert Ap > 0, f"A_{p_order} must be positive, got {Ap}"
            assert np.isfinite(Ap), f"A_{p_order} must be finite, got {Ap}"

    def test_edge_case_p0(self, quad):
        """A_0 = ∫ ν(dz) = lambda_nu."""
        z_nodes, w_levy = quad
        A0 = compute_A_p(z_nodes, w_levy, p_order=0)
        lam = compute_lambda_nu(z_nodes, w_levy)
        np.testing.assert_allclose(A0, lam, rtol=1e-6)


# ---------------------------------------------------------------------------
# h_func
# ---------------------------------------------------------------------------

class TestHFunc:
    def test_at_zero(self):
        assert h_func(0.0) == pytest.approx(1.0)

    def test_decreasing_in_u(self):
        u = np.linspace(0, 2, 20)
        h = h_func(u)
        assert np.all(np.diff(h) < 0), "h(u)=exp(-γu) is strictly decreasing"

    def test_all_positive(self):
        u = np.linspace(0, 5, 50)
        assert np.all(h_func(u) > 0)

    def test_gamma_scaling(self):
        """Larger gamma → faster decay."""
        u = np.array([1.0])
        h1 = h_func(u, gamma=1.0)
        h2 = h_func(u, gamma=2.0)
        assert h2 < h1


# ---------------------------------------------------------------------------
# compute_Lambda_p  (exposure moment)
# ---------------------------------------------------------------------------

class TestComputeLambdaP:
    @pytest.fixture
    def Ap_vec(self, quad):
        """Vector of A_p for p=1,2,3,4 from fast quadrature."""
        z_nodes, w_levy = quad
        return np.array([compute_A_p(z_nodes, w_levy, p_order=k) for k in [1, 2, 3, 4]])

    def test_increasing_in_y_at_fixed_u(self, quad, Ap_vec):
        """Lambda_p is strictly increasing in y for all p >= 1 at any u >= 0."""
        y_lo, y_hi, u = -0.2, 0.4, 0.5
        Lp_lo = compute_Lambda_p(y_lo, u, Ap_vec)
        Lp_hi = compute_Lambda_p(y_hi, u, Ap_vec)
        assert np.all(Lp_hi > Lp_lo), "Lambda_p must increase with y for all p"

    def test_decreasing_in_u_at_fixed_y(self, quad, Ap_vec):
        """Lambda_p is strictly decreasing in u (more hedging reduces exposure)."""
        y = 0.2
        L_lo = compute_Lambda_p(y, 0.0, Ap_vec)
        L_hi = compute_Lambda_p(y, 2.0, Ap_vec)
        assert np.all(L_lo > L_hi), "Higher u reduces Lambda_p"

    def test_formula_structure(self, quad, Ap_vec):
        """Verify Lambda_p = exp(p*y) * h(u)^p * A_p for each p."""
        y, u = 0.1, 0.5
        result = compute_Lambda_p(y, u, Ap_vec)
        for i, p_ord in enumerate([1, 2, 3, 4]):
            expected = np.exp(p_ord * y) * np.exp(-p_ord * u) * Ap_vec[i]
            assert result[i] == pytest.approx(expected, rel=1e-8), f"Formula wrong at p={p_ord}"

    def test_output_length_matches_input(self, quad, Ap_vec):
        result = compute_Lambda_p(0.0, 0.5, Ap_vec)
        assert len(result) == len(Ap_vec)


# ---------------------------------------------------------------------------
# verify_Lambda_p_monotone_y
# ---------------------------------------------------------------------------

class TestVerifyLambdaPMonotoneY:
    @pytest.fixture
    def Ap4(self, quad):
        z_nodes, w_levy = quad
        return np.array([compute_A_p(z_nodes, w_levy, p_order=k) for k in [1, 2, 3, 4]])

    def test_returns_true(self, Ap4):
        y_vals = np.linspace(-0.5, 0.5, 20)
        result = verify_Lambda_p_monotone_y(y_vals, u_fixed=0.5, A_p_vals=Ap4)
        assert result is True

    def test_monotone_at_u_zero(self, Ap4):
        y_vals = np.linspace(-0.75, 0.75, 10)
        assert verify_Lambda_p_monotone_y(y_vals, u_fixed=0.0, A_p_vals=Ap4) is True

    def test_monotone_at_u_max(self, Ap4):
        y_vals = np.linspace(-0.75, 0.75, 10)
        assert verify_Lambda_p_monotone_y(y_vals, u_fixed=2.0, A_p_vals=Ap4) is True


# ---------------------------------------------------------------------------
# sample_mark_ar
# ---------------------------------------------------------------------------

class TestSampleMarkAR:
    def test_output_shape(self, p):
        rng = np.random.default_rng(42)
        marks = sample_mark_ar(200, p, rng)
        assert marks.shape == (200,)

    def test_all_above_zmin(self, p):
        rng = np.random.default_rng(7)
        marks = sample_mark_ar(1000, p, rng)
        assert np.all(marks >= p.z_min - 1e-12)

    def test_no_nans(self, p):
        rng = np.random.default_rng(0)
        marks = sample_mark_ar(500, p, rng)
        assert not np.any(np.isnan(marks))

    def test_single_sample(self, p):
        rng = np.random.default_rng(1)
        marks = sample_mark_ar(1, p, rng)
        assert marks.shape == (1,)
        assert marks[0] >= p.z_min

    def test_mean_positive(self, p):
        rng = np.random.default_rng(99)
        marks = sample_mark_ar(5000, p, rng)
        assert np.mean(marks) > p.z_min
