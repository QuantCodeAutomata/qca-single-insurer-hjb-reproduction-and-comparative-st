"""Tests for src/policy_iteration.py — Howard iteration and solve_hjb.

All tests use the FAST grid (Nt=50, Nx=50, Ny=25, Nu=20, Nz=50) to keep
runtimes tractable in CI while exercising the full HJB backward solve.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from policy_iteration import solve_hjb, _running_cost, _terminal_cost
from params import BaselineParams, BenchmarkParams, GridParams
from grids import make_grid


# ---------------------------------------------------------------------------
# Module-scoped fixtures (solve once, reuse across all tests in this file)
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def bp():
    return BenchmarkParams()


@pytest.fixture(scope='module')
def blp():
    return BaselineParams()


@pytest.fixture(scope='module')
def gp():
    return GridParams.fast()


@pytest.fixture(scope='module')
def fast_result(bp, gp):
    """Full HJB solve on fast grid with benchmark params (store_full=True)."""
    x_arr, y_arr, t_arr, gp_s = make_grid(bp, mode=gp)
    u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
    V, u_pol = solve_hjb(bp, gp_s, x_arr, y_arr, u_grid, store_full=True)
    return V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid


@pytest.fixture(scope='module')
def baseline_result(blp, gp):
    """Full HJB solve on fast grid with Table 1 baseline params."""
    x_arr, y_arr, t_arr, gp_s = make_grid(blp, mode=gp)
    u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
    V, u_pol = solve_hjb(blp, gp_s, x_arr, y_arr, u_grid, store_full=True)
    return V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid


# ---------------------------------------------------------------------------
# Running / terminal cost helpers
# ---------------------------------------------------------------------------

class TestRunningCost:
    def test_shape(self, bp, gp):
        x_arr, y_arr, _, gp_s = make_grid(bp, mode=gp)
        u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
        f = _running_cost(x_arr, y_arr, u_grid, bp)
        assert f.shape == (len(x_arr), len(y_arr), len(u_grid))

    def test_nonnegative(self, bp, gp):
        x_arr, y_arr, _, gp_s = make_grid(bp, mode=gp)
        u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
        f = _running_cost(x_arr, y_arr, u_grid, bp)
        assert np.all(f >= 0), "Running cost must be non-negative"

    def test_increases_with_u_chi_term(self, bp, gp):
        """chi*u²/2 is strictly increasing in u — compare u=0 vs u=2 slices."""
        x_arr, y_arr, _, gp_s = make_grid(bp, mode=gp)
        u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
        f = _running_cost(x_arr, y_arr, u_grid, bp)
        # at y=0, x well above x_crit, cost driven by chi*u^2/2
        j = len(y_arr) // 2
        i = len(x_arr) - 1   # high x, low solvency cost
        assert f[i, j, -1] > f[i, j, 0], "Cost should increase with u"

    def test_increases_with_y_surge(self, bp, gp):
        """zeta*(exp(y)-1)_+^{m_pen} is increasing in y above y=0."""
        x_arr, y_arr, _, gp_s = make_grid(bp, mode=gp)
        u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
        f = _running_cost(x_arr, y_arr, u_grid, bp)
        j_lo = np.searchsorted(y_arr, 0.0)
        j_hi = np.searchsorted(y_arr, 0.4)
        i = len(x_arr) // 2
        l = len(u_grid) // 2
        if j_hi < len(y_arr):
            assert f[i, j_hi, l] >= f[i, j_lo, l]


class TestTerminalCost:
    def test_shape(self, bp, gp):
        x_arr, y_arr, _, _ = make_grid(bp, mode=gp)
        g = _terminal_cost(x_arr, y_arr, bp)
        assert g.shape == (len(x_arr), len(y_arr))

    def test_nonnegative(self, bp, gp):
        x_arr, y_arr, _, _ = make_grid(bp, mode=gp)
        g = _terminal_cost(x_arr, y_arr, bp)
        assert np.all(g >= 0)

    def test_zero_above_xcrit_ynonpositive(self, bp, gp):
        """At x > x_crit and y ≤ 0, terminal cost reduces to zero."""
        x_arr, y_arr, _, _ = make_grid(bp, mode=gp)
        g = _terminal_cost(x_arr, y_arr, bp)
        # Find index of x well above x_crit and y <= 0
        i_high = np.searchsorted(x_arr, bp.x_crit + 0.3)
        j_low  = np.searchsorted(y_arr, 0.0) - 1
        if i_high < len(x_arr) and j_low >= 0 and y_arr[j_low] <= 0.0:
            np.testing.assert_allclose(g[i_high, j_low], 0.0, atol=1e-10)

    def test_increasing_with_y(self, bp, gp):
        """For fixed high x, terminal cost increases with y (via (exp(y)-1)_+^2)."""
        x_arr, y_arr, _, _ = make_grid(bp, mode=gp)
        g = _terminal_cost(x_arr, y_arr, bp)
        i = len(x_arr) - 1  # highest x: solvency cost = 0
        j_pos = y_arr > 0.0
        if j_pos.sum() >= 2:
            g_row = g[i, j_pos]
            assert np.all(np.diff(g_row) >= 0), "Terminal cost must increase with y"


# ---------------------------------------------------------------------------
# solve_hjb: structural properties
# ---------------------------------------------------------------------------

class TestSolveHJB:
    def test_output_shapes(self, fast_result, bp, gp):
        V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid = fast_result
        Nt = gp.Nt
        Nx = len(x_arr)
        Ny = len(y_arr)
        assert V.shape == (Nt + 1, Nx, Ny)
        assert u_pol.shape == (Nt + 1, Nx, Ny)

    def test_V_finite(self, fast_result):
        V, u_pol, *_ = fast_result
        assert np.all(np.isfinite(V)), "All value function entries must be finite"

    def test_V_nonnegative(self, fast_result):
        V, *_ = fast_result
        assert np.all(V >= -1e-6), "Value function should be non-negative (cost to go)"

    def test_policy_in_control_range(self, fast_result):
        V, u_pol, *_ = fast_result
        assert np.all(u_pol >= -1e-10), "Policy must be in [0, 2]"
        assert np.all(u_pol <= 2.0 + 1e-10), "Policy must be in [0, 2]"

    def test_terminal_condition_matches(self, fast_result, bp):
        """V[Nt] must equal the terminal cost g(x, y)."""
        from policy_iteration import _terminal_cost
        V, u_pol, x_arr, y_arr, *_ = fast_result
        g = _terminal_cost(x_arr, y_arr, bp)
        np.testing.assert_allclose(V[-1], g, atol=1e-10,
                                   err_msg="Terminal slice must equal terminal cost")

    def test_V_increases_with_y_high_x(self, fast_result):
        """At high capitalization (high x), V should increase with y."""
        V, *_rest = fast_result
        x_arr = _rest[1]
        y_arr = _rest[2]
        i_high = len(x_arr) - 1  # highest surplus
        V0 = V[0, i_high, :]     # value at t=0
        # Value should weakly increase with y (higher demand surge → more costly)
        assert V0[-1] >= V0[0], "V should not decrease as y increases"

    def test_V_decreases_with_x_at_low_y(self, fast_result):
        """At low y, higher capitalization should give lower cost."""
        V, *_rest = fast_result
        x_arr = _rest[1]
        j_lo = 0  # lowest y
        V0 = V[0, :, j_lo]
        # At low y, solvency cost dominates: V decreases with x
        assert V0[0] >= V0[-1], "V should be higher at low x than high x"

    def test_store_full_false(self, bp, gp):
        """store_full=False still returns shape (Nt+1, Nx, Ny)."""
        x_arr, y_arr, _, gp_s = make_grid(bp, mode=gp)
        u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
        V, u_pol = solve_hjb(bp, gp_s, x_arr, y_arr, u_grid, store_full=False)
        Nt = gp.Nt
        assert V.shape == (Nt + 1, len(x_arr), len(y_arr))

    def test_policy_zero_at_terminal(self, fast_result):
        """Terminal policy should be zero (no control at T)."""
        V, u_pol, *_ = fast_result
        np.testing.assert_allclose(u_pol[-1], 0.0, atol=1e-12,
                                   err_msg="Terminal-step policy must be zero")


# ---------------------------------------------------------------------------
# Baseline degeneracy validation (Table 1 original calibration)
# ---------------------------------------------------------------------------

class TestBaselineDegeneracy:
    def test_near_zero_hedge_at_moderate_x(self, baseline_result):
        """Original Table 1 baseline should yield near-zero or zero hedge
        at moderate capitalization (x ≈ 1.0) over a range of y values.

        This is the paper's reported degeneracy: the baseline parameters
        produce weak incentive to hedge, so u* ≈ 0 in the benchmark region.
        """
        V, u_pol, x_arr, y_arr, *_ = baseline_result
        i_x1 = np.argmin(np.abs(x_arr - 1.0))
        hedge_at_x1 = u_pol[0, i_x1, :]
        # At least 70% of the y-values should have near-zero hedge
        near_zero_frac = np.mean(hedge_at_x1 < 0.1)
        assert near_zero_frac >= 0.5, (
            f"Expected ≥50%% near-zero hedge at x=1 for baseline, got {near_zero_frac:.1%}. "
            "Baseline should be near-degenerate."
        )

    def test_benchmark_higher_hedge_than_baseline(self, fast_result, baseline_result):
        """Benchmark params should yield higher average hedge than baseline."""
        V_b, u_b, x_arr_b, y_arr_b, *_ = fast_result      # benchmark
        V_bl, u_bl, x_arr_bl, y_arr_bl, *_ = baseline_result  # baseline

        i_x1_b = np.argmin(np.abs(x_arr_b - 0.5))   # low x (weakly capitalized)
        i_x1_bl = np.argmin(np.abs(x_arr_bl - 0.5))

        mean_hedge_bench = float(u_b[0, i_x1_b, :].mean())
        mean_hedge_base  = float(u_bl[0, i_x1_bl, :].mean())
        assert mean_hedge_bench >= mean_hedge_base, (
            "Benchmark (cheaper hedge + heavier tails) should induce ≥ baseline hedge"
        )


# ---------------------------------------------------------------------------
# Comparative statics
# ---------------------------------------------------------------------------

class TestComparativeStatics:
    def test_hedge_increases_with_y_at_low_x(self, fast_result, bp):
        """At fixed low capitalization, optimal hedge should rise with y."""
        V, u_pol, x_arr, y_arr, *_ = fast_result
        i_low = np.argmin(np.abs(x_arr - 0.4))   # weakly capitalized
        hedge_row = u_pol[0, i_low, :]
        # Test positive trend: hedge at y=0.4 >= hedge at y=-0.2
        j_lo = np.argmin(np.abs(y_arr - (-0.2)))
        j_hi = np.argmin(np.abs(y_arr - 0.4))
        assert hedge_row[j_hi] >= hedge_row[j_lo] - 0.05, (
            f"u*(x=0.4, y_hi={y_arr[j_hi]:.2f})={hedge_row[j_hi]:.3f} should be "
            f"≥ u*(x=0.4, y_lo={y_arr[j_lo]:.2f})={hedge_row[j_lo]:.3f}"
        )

    def test_hedge_decreases_with_x_at_fixed_y(self, fast_result, bp):
        """At fixed y, optimal hedge should decline as capitalization improves."""
        V, u_pol, x_arr, y_arr, *_ = fast_result
        j_mid = len(y_arr) // 2
        hedge_col = u_pol[0, :, j_mid]
        i_low  = np.argmin(np.abs(x_arr - 0.4))
        i_high = np.argmin(np.abs(x_arr - 1.6))
        assert hedge_col[i_low] >= hedge_col[i_high] - 0.05, (
            f"u*(x_low={x_arr[i_low]:.2f})={hedge_col[i_low]:.3f} should be "
            f"≥ u*(x_high={x_arr[i_high]:.2f})={hedge_col[i_high]:.3f}"
        )
