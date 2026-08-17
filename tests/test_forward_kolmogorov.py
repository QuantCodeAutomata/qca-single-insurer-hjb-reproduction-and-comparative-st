"""Tests for src/forward_kolmogorov.py.

Covers assemble_adjoint_operator, propagate_forward,
compute_moments, and compute_mfg_running_cost.
"""

import sys
import os

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from forward_kolmogorov import (
    assemble_adjoint_operator,
    propagate_forward,
    compute_moments,
    compute_mfg_running_cost,
)
from params import BenchmarkParams, MFGParams, GridParams
from grids import make_grid
from levy import build_jump_quadrature, compute_A_p


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def bp():
    return BenchmarkParams()


@pytest.fixture(scope='module')
def mfg_p():
    return MFGParams()


@pytest.fixture(scope='module')
def grid_and_gp(bp):
    """Single source of truth: make_grid populates dx/dy/dt/du on gp."""
    x_arr, y_arr, t_arr, gp = make_grid(bp, mode='FAST')
    return x_arr, y_arr, t_arr, gp


@pytest.fixture(scope='module')
def gp(grid_and_gp):
    return grid_and_gp[3]


@pytest.fixture(scope='module')
def grid(grid_and_gp):
    return grid_and_gp[0], grid_and_gp[1], grid_and_gp[2]


@pytest.fixture(scope='module')
def quadrature(bp, gp):
    return build_jump_quadrature(bp, gp)


@pytest.fixture(scope='module')
def A1(bp, gp, quadrature):
    z_nodes, w_levy = quadrature
    return compute_A_p(z_nodes, w_levy, p_order=1)


@pytest.fixture(scope='module')
def const_policy(grid, gp):
    """Constant u=0.10 policy array."""
    x_arr, y_arr, _ = grid
    u_val = 0.10
    return np.full((gp.Nt + 1, len(x_arr), len(y_arr)), u_val)


@pytest.fixture(scope='module')
def delta_m0(grid):
    """Initial mass concentrated at node nearest (1, 0)."""
    x_arr, y_arr, _ = grid
    m0 = np.zeros((len(x_arr), len(y_arr)))
    ix = int(np.argmin(np.abs(x_arr - 1.0)))
    iy = int(np.argmin(np.abs(y_arr - 0.0)))
    m0[ix, iy] = 1.0
    return m0


# ---------------------------------------------------------------------------
# TestAssembleAdjointOperator
# ---------------------------------------------------------------------------

class TestAssembleAdjointOperator:

    def test_returns_sparse(self, grid, bp, gp, A1, const_policy):
        x_arr, y_arr, _ = grid
        u_policy = const_policy[0]
        A_adj = assemble_adjoint_operator(x_arr, y_arr, u_policy, bp, gp, A1)
        assert sp.issparse(A_adj)

    def test_shape(self, grid, bp, gp, A1, const_policy):
        x_arr, y_arr, _ = grid
        N = len(x_arr) * len(y_arr)
        u_policy = const_policy[0]
        A_adj = assemble_adjoint_operator(x_arr, y_arr, u_policy, bp, gp, A1)
        assert A_adj.shape == (N, N)

    def test_is_transpose_of_backward(self, grid, bp, gp, A1, const_policy):
        """Adjoint operator should be the transpose of the backward local operator."""
        from hjb_operator import assemble_local_operator_fast
        x_arr, y_arr, _ = grid
        u_policy = const_policy[0]
        A_bwd = assemble_local_operator_fast(x_arr, y_arr, u_policy, bp, gp, A1)
        A_adj = assemble_adjoint_operator(x_arr, y_arr, u_policy, bp, gp, A1)
        # The adjoint should equal the transpose of the backward operator
        diff = (A_adj - A_bwd.T).toarray()
        assert np.max(np.abs(diff)) < 1e-12, \
            "Adjoint operator must equal transpose of backward operator"


# ---------------------------------------------------------------------------
# TestPropagateForward
# ---------------------------------------------------------------------------

class TestPropagateForward:

    @pytest.fixture(scope='class')
    def m_traj(self, grid, bp, gp, quadrature, A1, const_policy, delta_m0):
        x_arr, y_arr, _ = grid
        z_nodes, w_levy = quadrature
        return propagate_forward(
            delta_m0, const_policy, x_arr, y_arr,
            z_nodes, w_levy, bp, gp, A1,
        )

    def test_shape(self, m_traj, grid, gp):
        x_arr, y_arr, _ = grid
        Nt = gp.Nt
        assert m_traj.shape == (Nt + 1, len(x_arr), len(y_arr))

    def test_nonneg(self, m_traj):
        assert np.all(m_traj >= -1e-12), \
            "Mass distribution must be non-negative (up to floating-point tolerance)"

    def test_mass_conservation_at_t0(self, m_traj):
        mass0 = float(np.sum(m_traj[0]))
        assert abs(mass0 - 1.0) < 1e-10, f"Initial mass should be 1, got {mass0}"

    def test_mass_approximately_conserved(self, m_traj):
        """Each time step should have total mass ≈ 1 (within renormalisation tol)."""
        masses = m_traj.sum(axis=(1, 2))
        max_deviation = float(np.max(np.abs(masses - 1.0)))
        assert max_deviation < 1e-8, \
            f"Max mass deviation = {max_deviation:.2e} > 1e-8"

    def test_finite(self, m_traj):
        assert np.all(np.isfinite(m_traj)), "Mass trajectory must be finite everywhere"

    def test_initial_mass_at_x0_y0(self, m_traj, delta_m0):
        """The initial slice m_traj[0] should equal the input m0."""
        assert np.allclose(m_traj[0], delta_m0, atol=1e-14)


# ---------------------------------------------------------------------------
# TestComputeMoments
# ---------------------------------------------------------------------------

class TestComputeMoments:

    @pytest.fixture(scope='class')
    def m_traj(self, grid, bp, gp, quadrature, A1, const_policy, delta_m0):
        x_arr, y_arr, _ = grid
        z_nodes, w_levy = quadrature
        return propagate_forward(
            delta_m0, const_policy, x_arr, y_arr,
            z_nodes, w_levy, bp, gp, A1,
        )

    def test_shapes(self, m_traj, grid, bp, gp):
        x_arr, y_arr, _ = grid
        M_D, M_S = compute_moments(m_traj, x_arr, y_arr, bp)
        assert M_D.shape == (gp.Nt + 1,)
        assert M_S.shape == (gp.Nt + 1,)

    def test_nonneg(self, m_traj, grid, bp):
        x_arr, y_arr, _ = grid
        M_D, M_S = compute_moments(m_traj, x_arr, y_arr, bp)
        assert np.all(M_D >= -1e-12)
        assert np.all(M_S >= -1e-12)

    def test_finite(self, m_traj, grid, bp):
        x_arr, y_arr, _ = grid
        M_D, M_S = compute_moments(m_traj, x_arr, y_arr, bp)
        assert np.all(np.isfinite(M_D))
        assert np.all(np.isfinite(M_S))

    def test_M_S_positive_near_xcrit(self, grid, bp, gp):
        """Mass below x_crit should give positive M_S."""
        x_arr, y_arr, _ = grid
        m0 = np.zeros((len(x_arr), len(y_arr)))
        # Place all mass at x=0 (which is below x_crit=0.5)
        m0[0, len(y_arr) // 2] = 1.0
        m_traj_single = m0[np.newaxis, ...]  # shape (1, Nx, Ny)
        _, M_S = compute_moments(m_traj_single, x_arr, y_arr, bp)
        assert M_S[0] > 0, "Mass at x<x_crit should give M_S > 0"

    def test_M_D_zero_when_mass_at_y_leq_zero(self, grid, bp):
        """psi_D = (exp(y)-1)_+ = 0 for y <= 0; M_D should be ≈ 0."""
        x_arr, y_arr, _ = grid
        m0 = np.zeros((len(x_arr), len(y_arr)))
        # Place mass only at y-nodes where y <= 0
        neg_y_idx = int(np.argmin(np.abs(y_arr - 0.0)))
        m0[len(x_arr) // 2, neg_y_idx] = 1.0
        m_traj_single = m0[np.newaxis, ...]
        M_D, _ = compute_moments(m_traj_single, x_arr, y_arr, bp)
        # At y=0, (exp(0)-1) = 0, so M_D should be essentially 0
        assert M_D[0] < 1e-6, f"M_D at y=0 should be ≈0, got {M_D[0]:.2e}"


# ---------------------------------------------------------------------------
# TestComputeMFGRunningCost
# ---------------------------------------------------------------------------

class TestComputeMFGRunningCost:

    @pytest.fixture(scope='class')
    def coupling(self, grid, mfg_p, gp):
        x_arr, y_arr, _ = grid
        Nt = gp.Nt
        M_D = np.ones(Nt + 1) * 0.1
        M_S = np.ones(Nt + 1) * 0.2
        F_arr = compute_mfg_running_cost(M_D, M_S, x_arr, y_arr, mfg_p, Nt)
        return F_arr, x_arr, y_arr, Nt

    def test_shape(self, coupling, grid, gp):
        F_arr, x_arr, y_arr, Nt = coupling
        assert F_arr.shape == (Nt + 1, len(x_arr), len(y_arr))

    def test_nonneg(self, coupling):
        F_arr, *_ = coupling
        assert np.all(F_arr >= -1e-12), "Interaction cost must be non-negative"

    def test_finite(self, coupling):
        F_arr, *_ = coupling
        assert np.all(np.isfinite(F_arr))

    def test_larger_M_D_increases_F_at_high_y(self, grid, mfg_p, gp):
        """Larger M_D should increase F at regions with y > 0 (psi_D > 0)."""
        x_arr, y_arr, _ = grid
        Nt = gp.Nt
        M_S = np.zeros(Nt + 1)
        M_D_lo = np.ones(Nt + 1) * 0.1
        M_D_hi = np.ones(Nt + 1) * 0.5
        F_lo = compute_mfg_running_cost(M_D_lo, M_S, x_arr, y_arr, mfg_p, Nt)
        F_hi = compute_mfg_running_cost(M_D_hi, M_S, x_arr, y_arr, mfg_p, Nt)
        iy_pos = int(np.argmin(np.abs(y_arr - 0.2)))
        ix_mid = len(x_arr) // 2
        assert F_hi[0, ix_mid, iy_pos] > F_lo[0, ix_mid, iy_pos], \
            "Larger M_D must raise F at y > 0"

    def test_zero_coupling_gives_zero_F(self, grid, mfg_p, gp):
        """When gamma_D = gamma_S = 0 (and M_D = M_S = 0), F should be zero."""
        import copy
        p_no_coupling = copy.copy(mfg_p)
        p_no_coupling.gamma_D = 0.0
        p_no_coupling.gamma_S = 0.0
        x_arr, y_arr, _ = grid
        Nt = gp.Nt
        M_D = np.ones(Nt + 1) * 0.1
        M_S = np.ones(Nt + 1) * 0.2
        F_arr = compute_mfg_running_cost(M_D, M_S, x_arr, y_arr, p_no_coupling, Nt)
        assert np.max(np.abs(F_arr)) < 1e-14, \
            "With zero coupling coefficients, F must be identically zero"
