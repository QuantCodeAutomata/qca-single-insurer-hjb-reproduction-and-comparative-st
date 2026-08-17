"""Tests for src/mc.py — Monte Carlo path simulation.

Uses the FAST grid (Nt=50, Nx=50, Ny=25, Nu=20, Nz=50) and small n_paths
so that the test suite remains fast while exercising all major code paths.

Return keys from run_mc:
  'P_weak'         – probability surplus falls below x_crit
  'E_hedging_cost' – expected discounted hedging expenditure
  'ci_P_weak'      – (lo, hi) 95 % CI for P_weak
  'paths_X'        – (n_paths, Nt+1) only when n_paths <= 5000
  'paths_Y'        – (n_paths, Nt+1) only when n_paths <= 5000
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from mc import run_mc
from policy_iteration import solve_hjb
from params import BenchmarkParams, GridParams
from grids import make_grid
from levy import build_jump_quadrature, compute_A_p


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def bp():
    return BenchmarkParams()


@pytest.fixture(scope='module')
def gp():
    return GridParams.fast()


@pytest.fixture(scope='module')
def full_solve(bp, gp):
    """Full HJB solve → (V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid)."""
    x_arr, y_arr, t_arr, gp_s = make_grid(bp, mode=gp)
    u_grid = np.linspace(0.0, 2.0, gp_s.Nu + 1)
    V, u_pol = solve_hjb(bp, gp_s, x_arr, y_arr, u_grid, store_full=True)
    return V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid


@pytest.fixture(scope='module')
def quad_and_A1(bp, full_solve):
    *_, gp_s, __ = full_solve
    z_nodes, w_levy = build_jump_quadrature(bp, gp_s)
    A1 = compute_A_p(z_nodes, w_levy, p_order=1)
    return z_nodes, w_levy, A1


@pytest.fixture(scope='module')
def mc_result(bp, full_solve, quad_and_A1):
    """Run 200 MC paths with the optimal feedback policy (n_paths<=5000 → paths stored)."""
    V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid = full_solve
    z_nodes, w_levy, A1 = quad_and_A1
    return run_mc(
        bp,
        x0=1.0, y0=0.0,
        u_policy_arr=u_pol,
        x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
        n_paths=200, seed=42,
        A1_quad=A1,
    )


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------

class TestMCOutputStructure:
    def test_required_keys_present(self, mc_result):
        required = {'P_weak', 'E_hedging_cost', 'ci_P_weak'}
        for k in required:
            assert k in mc_result, f"Missing required key: {k!r}"

    def test_path_arrays_present_small_n(self, mc_result, gp):
        """n_paths=200 ≤ 5000, so paths_X/paths_Y should be present."""
        assert 'paths_X' in mc_result, "paths_X should be stored for n_paths≤5000"
        assert 'paths_Y' in mc_result, "paths_Y should be stored for n_paths≤5000"

    def test_path_shapes(self, mc_result, gp):
        Nt = gp.Nt
        n_paths = 200
        assert mc_result['paths_X'].shape == (n_paths, Nt + 1)
        assert mc_result['paths_Y'].shape == (n_paths, Nt + 1)

    def test_initial_values(self, mc_result):
        """All paths should start at (X0, Y0) = (1.0, 0.0)."""
        np.testing.assert_allclose(mc_result['paths_X'][:, 0], 1.0, atol=1e-12)
        np.testing.assert_allclose(mc_result['paths_Y'][:, 0], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Statistical properties
# ---------------------------------------------------------------------------

class TestMCStatistics:
    def test_P_weak_in_unit_interval(self, mc_result):
        P = mc_result['P_weak']
        assert 0.0 <= P <= 1.0, f"P_weak={P} out of [0,1]"

    def test_E_hedging_cost_nonnegative(self, mc_result):
        assert mc_result['E_hedging_cost'] >= 0.0

    def test_ci_P_weak_brackets_estimate(self, mc_result):
        lo, hi = mc_result['ci_P_weak']
        P = mc_result['P_weak']
        assert lo <= P <= hi, f"P_weak={P} outside CI [{lo},{hi}]"

    def test_ci_P_weak_bounds_valid(self, mc_result):
        lo, hi = mc_result['ci_P_weak']
        assert 0.0 <= lo <= hi <= 1.0

    def test_Y_paths_finite(self, mc_result):
        assert np.all(np.isfinite(mc_result['paths_Y'])), "Y paths must be finite"

    def test_X_paths_finite(self, mc_result):
        assert np.all(np.isfinite(mc_result['paths_X'])), "X paths must be finite"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

class TestSeedReproducibility:
    def test_same_seed_same_result(self, bp, full_solve, quad_and_A1):
        """Same seed must produce identical paths."""
        V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid = full_solve
        _, __, A1 = quad_and_A1
        kwargs = dict(p=bp, x0=1.0, y0=0.0, u_policy_arr=u_pol,
                      x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
                      n_paths=50, seed=7, A1_quad=A1)
        r1 = run_mc(**kwargs)
        r2 = run_mc(**kwargs)
        np.testing.assert_array_equal(r1['paths_X'], r2['paths_X'])
        np.testing.assert_array_equal(r1['paths_Y'], r2['paths_Y'])

    def test_different_seed_different_paths(self, bp, full_solve, quad_and_A1):
        V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid = full_solve
        _, __, A1 = quad_and_A1
        r1 = run_mc(bp, x0=1.0, y0=0.0, u_policy_arr=u_pol,
                    x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
                    n_paths=50, seed=1, A1_quad=A1)
        r2 = run_mc(bp, x0=1.0, y0=0.0, u_policy_arr=u_pol,
                    x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
                    n_paths=50, seed=2, A1_quad=A1)
        assert not np.array_equal(r1['paths_X'], r2['paths_X']), \
            "Different seeds should produce different paths"


# ---------------------------------------------------------------------------
# Zero-hedge vs. optimal-hedge comparison
# ---------------------------------------------------------------------------

class TestZeroVsOptimalHedge:
    def test_optimal_hedge_does_not_worsen_P_weak(self, bp, full_solve, quad_and_A1):
        """Optimal feedback hedge should not increase P_weak by a large margin."""
        V, u_pol, x_arr, y_arr, t_arr, gp_s, u_grid = full_solve
        _, __, A1 = quad_and_A1

        res_opt = run_mc(
            bp, x0=1.0, y0=0.0,
            u_policy_arr=u_pol, x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
            n_paths=300, seed=42, A1_quad=A1,
        )
        res_zero = run_mc(
            bp, x0=1.0, y0=0.0,
            u_policy_func=lambda x, y: 0.0,
            x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
            n_paths=300, seed=42, A1_quad=A1,
        )
        # Allow generous MC tolerance of 0.15
        assert res_opt['P_weak'] <= res_zero['P_weak'] + 0.15, (
            f"Optimal hedge P_weak={res_opt['P_weak']:.3f} should be ≤ "
            f"zero-hedge P_weak={res_zero['P_weak']:.3f} + tolerance"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_high_x0_low_P_weak(self, bp, full_solve, quad_and_A1):
        """Starting at high surplus should give low ruin probability."""
        V, u_pol, x_arr, y_arr, t_arr, *_ = full_solve
        _, __, A1 = quad_and_A1
        res = run_mc(
            bp, x0=2.5, y0=0.0,
            u_policy_arr=u_pol, x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
            n_paths=200, seed=10, A1_quad=A1,
        )
        assert res['P_weak'] < 0.60, (
            f"High x0=2.5 expected P_weak<0.60, got {res['P_weak']:.3f}"
        )

    def test_low_x0_finite_P_weak(self, bp, full_solve, quad_and_A1):
        """Starting near x_crit with high y should give finite P_weak."""
        V, u_pol, x_arr, y_arr, t_arr, *_ = full_solve
        _, __, A1 = quad_and_A1
        res = run_mc(
            bp, x0=0.55, y0=0.3,
            u_policy_arr=u_pol, x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
            n_paths=200, seed=11, A1_quad=A1,
        )
        assert 0.0 <= res['P_weak'] <= 1.0

    def test_callable_policy_runs(self, bp, full_solve, quad_and_A1):
        """Callable policy interface should work without array inputs."""
        V, u_pol, x_arr, y_arr, t_arr, *_ = full_solve
        _, __, A1 = quad_and_A1
        res = run_mc(
            bp, x0=1.0, y0=0.0,
            u_policy_func=lambda x, y: 0.5,
            x_arr=x_arr, y_arr=y_arr, t_arr=t_arr,
            n_paths=50, seed=0, A1_quad=A1,
        )
        assert 'P_weak' in res
        assert 0.0 <= res['P_weak'] <= 1.0
