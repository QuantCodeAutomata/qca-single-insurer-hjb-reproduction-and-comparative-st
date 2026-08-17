"""Tests for src/mfg_solver.py.

Covers init_delta_mass and solve_mfg.  Uses an ultra-coarse grid
so tests run in seconds while still checking the API contracts.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from mfg_solver import init_delta_mass, solve_mfg
from params import MFGParams, GridParams
from grids import make_grid


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def mfg_p():
    return MFGParams()


@pytest.fixture(scope='module')
def grid_and_gp(mfg_p):
    """Single source of truth: make_grid populates dx/dy/dt/du on gp."""
    x_arr, y_arr, t_arr, gp = make_grid(mfg_p, mode='FAST')
    return x_arr, y_arr, t_arr, gp


@pytest.fixture(scope='module')
def gp(grid_and_gp):
    """Ultra-coarse grid so solve_mfg completes in < 10 s in CI."""
    return grid_and_gp[3]


@pytest.fixture(scope='module')
def grid(grid_and_gp):
    return grid_and_gp[0], grid_and_gp[1], grid_and_gp[2]


@pytest.fixture(scope='module')
def u_grid(mfg_p, gp):
    from grids import build_state_grid
    g = build_state_grid(mfg_p, gp)
    return g['u']  # build_state_grid returns key 'u', not 'u_arr'


# ---------------------------------------------------------------------------
# TestInitDeltaMass
# ---------------------------------------------------------------------------

class TestInitDeltaMass:

    def test_sums_to_one(self, grid):
        x_arr, y_arr, _ = grid
        m0 = init_delta_mass(1.0, 0.0, x_arr, y_arr)
        assert abs(float(np.sum(m0)) - 1.0) < 1e-12

    def test_nonneg(self, grid):
        x_arr, y_arr, _ = grid
        m0 = init_delta_mass(1.0, 0.0, x_arr, y_arr)
        assert np.all(m0 >= 0.0)

    def test_shape(self, grid):
        x_arr, y_arr, _ = grid
        m0 = init_delta_mass(1.0, 0.0, x_arr, y_arr)
        assert m0.shape == (len(x_arr), len(y_arr))

    def test_peak_near_x0_y0(self, grid):
        """The mass peak should be at the node nearest to (x0, y0)."""
        x_arr, y_arr, _ = grid
        x0, y0 = 1.0, 0.0
        m0 = init_delta_mass(x0, y0, x_arr, y_arr)
        ix_peak, iy_peak = np.unravel_index(np.argmax(m0), m0.shape)
        ix_expected = int(np.argmin(np.abs(x_arr - x0)))
        iy_expected = int(np.argmin(np.abs(y_arr - y0)))
        assert ix_peak == ix_expected
        assert iy_peak == iy_expected

    def test_boundary_x0(self, grid):
        """Works when x0 is at the boundary of the grid."""
        x_arr, y_arr, _ = grid
        m0 = init_delta_mass(float(x_arr[0]), 0.0, x_arr, y_arr)
        assert abs(float(np.sum(m0)) - 1.0) < 1e-12
        assert m0[0, int(np.argmin(np.abs(y_arr)))] > 0.0

    def test_different_init_points_differ(self, grid):
        x_arr, y_arr, _ = grid
        m0a = init_delta_mass(1.0, 0.0, x_arr, y_arr)
        m0b = init_delta_mass(0.5, 0.2, x_arr, y_arr)
        assert not np.allclose(m0a, m0b), "Different init points should give different mass"


# ---------------------------------------------------------------------------
# TestSolveMFG  (single iteration to check API contract)
# ---------------------------------------------------------------------------

class TestSolveMFG:
    """Runs solve_mfg with max_iter=1 to verify output structure without
    waiting for full convergence."""

    @pytest.fixture(scope='class')
    def mfg_result(self, mfg_p, gp, grid, u_grid):
        x_arr, y_arr, _ = grid
        return solve_mfg(
            mfg_p, gp, x_arr, y_arr, u_grid,
            x0=1.0, y0=0.0,
            init_type='delta',
            max_iter=1,       # single iteration: just check the API
            tol_mfg=1e-3,
        )

    def test_required_keys(self, mfg_result):
        expected_keys = {
            'V_mfg', 'u_policy_mfg', 'm_traj',
            'residuals', 'converged', 'n_iters', 'M_D', 'M_S',
        }
        assert expected_keys.issubset(set(mfg_result.keys()))

    def test_V_mfg_shape(self, mfg_result, grid, gp):
        x_arr, y_arr, _ = grid
        V = mfg_result['V_mfg']
        assert V.shape == (gp.Nt + 1, len(x_arr), len(y_arr))

    def test_V_mfg_finite(self, mfg_result):
        assert np.all(np.isfinite(mfg_result['V_mfg'])), \
            "Equilibrium value function must be finite"

    def test_V_mfg_nonneg(self, mfg_result):
        assert np.all(mfg_result['V_mfg'] >= -1e-8), \
            "Value function should be non-negative (cost minimisation)"

    def test_policy_in_range(self, mfg_result, mfg_p):
        u_max = float(getattr(mfg_p, 'u_max', 2.0))
        u_pol = mfg_result['u_policy_mfg']
        assert np.all(u_pol >= 0.0 - 1e-12)
        assert np.all(u_pol <= u_max + 1e-12)

    def test_m_traj_shape(self, mfg_result, grid, gp):
        x_arr, y_arr, _ = grid
        m = mfg_result['m_traj']
        assert m.shape == (gp.Nt + 1, len(x_arr), len(y_arr))

    def test_m_traj_nonneg(self, mfg_result):
        assert np.all(mfg_result['m_traj'] >= -1e-12)

    def test_m_traj_mass_conservation(self, mfg_result):
        masses = mfg_result['m_traj'].sum(axis=(1, 2))
        max_deviation = float(np.max(np.abs(masses - 1.0)))
        assert max_deviation < 1e-6, \
            f"Mass deviation {max_deviation:.2e} exceeds tolerance"

    def test_residuals_list(self, mfg_result):
        assert isinstance(mfg_result['residuals'], list)
        assert len(mfg_result['residuals']) == mfg_result['n_iters']

    def test_M_D_M_S_shapes(self, mfg_result, gp):
        assert mfg_result['M_D'].shape == (gp.Nt + 1,)
        assert mfg_result['M_S'].shape == (gp.Nt + 1,)

    def test_M_D_M_S_nonneg(self, mfg_result):
        assert np.all(mfg_result['M_D'] >= -1e-12)
        assert np.all(mfg_result['M_S'] >= -1e-12)

    def test_converged_bool(self, mfg_result):
        assert isinstance(mfg_result['converged'], bool)


# ---------------------------------------------------------------------------
# TestSolveMFG_InitTypes  (verify all four init types run without error)
# ---------------------------------------------------------------------------

class TestSolveMFGInitTypes:

    @pytest.mark.parametrize('init_type', ['delta', 'no_control', 'max_control', 'mid_control'])
    def test_init_type_runs(self, mfg_p, gp, grid, u_grid, init_type):
        x_arr, y_arr, _ = grid
        result = solve_mfg(
            mfg_p, gp, x_arr, y_arr, u_grid,
            x0=1.0, y0=0.0,
            init_type=init_type,
            max_iter=1,
            tol_mfg=1e-3,
        )
        assert 'V_mfg' in result
        assert np.all(np.isfinite(result['V_mfg']))


# ---------------------------------------------------------------------------
# TestSolveMFGZeroCoupling  (gamma_D = gamma_S = 0 reproduces independent HJB)
# ---------------------------------------------------------------------------

class TestSolveMFGZeroCoupling:

    def test_zero_coupling_V_close_to_independent(self, mfg_p, gp, grid, u_grid):
        """With gamma_D = gamma_S = 0 the MFG value should equal the
        independent HJB value (same problem)."""
        import copy
        from policy_iteration import solve_hjb

        p_ind = copy.copy(mfg_p)
        p_ind.gamma_D = 0.0
        p_ind.gamma_S = 0.0

        x_arr, y_arr, _ = grid

        V_ind, _ = solve_hjb(p_ind, gp, x_arr, y_arr, u_grid, store_full=False)

        result = solve_mfg(
            p_ind, gp, x_arr, y_arr, u_grid,
            x0=1.0, y0=0.0,
            init_type='delta',
            max_iter=1,
            tol_mfg=1e-3,
        )
        V_mfg = result['V_mfg']

        # V_ind is (Nt+1, Nx, Ny) or (Nx, Ny); compare at t=0
        if V_ind.ndim == 2:
            V_ind_t0 = V_ind
        else:
            V_ind_t0 = V_ind[0]

        max_diff = float(np.max(np.abs(V_mfg[0] - V_ind_t0)))
        # Within one MFG iteration with zero coupling the values should be
        # numerically identical.
        assert max_diff < 1e-8, \
            f"Zero-coupling MFG value differs from independent by {max_diff:.2e}"
