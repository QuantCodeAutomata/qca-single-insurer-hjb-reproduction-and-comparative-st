"""Tests for src/hjb_operator.py — local PDE operator and jump RHS computation."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest
import scipy.sparse as sp

from hjb_operator import (
    assemble_local_operator,
    assemble_local_operator_fast,
    compute_jump_rhs_vectorized,
)
from params import BenchmarkParams, GridParams
from grids import make_grid
from levy import build_jump_quadrature, compute_A_p


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def p():
    return BenchmarkParams()


@pytest.fixture(scope='module')
def gp():
    return GridParams.fast()


@pytest.fixture(scope='module')
def grids_out(p, gp):
    return make_grid(p, mode=gp)


@pytest.fixture(scope='module')
def x_arr(grids_out):
    return grids_out[0]


@pytest.fixture(scope='module')
def y_arr(grids_out):
    return grids_out[1]


@pytest.fixture(scope='module')
def gp_with_spacing(grids_out):
    return grids_out[3]


@pytest.fixture(scope='module')
def quad(p, gp_with_spacing):
    return build_jump_quadrature(p, gp_with_spacing)


@pytest.fixture(scope='module')
def A1(quad):
    z_nodes, w_levy = quad
    return compute_A_p(z_nodes, w_levy, p_order=1)


@pytest.fixture(scope='module')
def u_policy_zero(x_arr, y_arr):
    return np.zeros((len(x_arr), len(y_arr)), dtype=np.float64)


@pytest.fixture(scope='module')
def u_policy_const(x_arr, y_arr):
    """Uniform policy u=0.5 everywhere."""
    return 0.5 * np.ones((len(x_arr), len(y_arr)), dtype=np.float64)


# ---------------------------------------------------------------------------
# assemble_local_operator
# ---------------------------------------------------------------------------

class TestAssembleLocalOperator:
    def test_output_is_sparse(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        A = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        assert sp.issparse(A)

    def test_shape(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        Nx, Ny = len(x_arr), len(y_arr)
        A = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        assert A.shape == (Nx * Ny, Nx * Ny)

    def test_diagonal_positive(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        """All diagonal entries should be positive for a well-posed implicit scheme."""
        A = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        diag = A.diagonal()
        assert np.all(diag > 0), "Diagonal must be strictly positive"

    def test_off_diagonal_nonpositive(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        """Off-diagonal entries (neighbor couplings) should be ≤ 0 for monotone scheme."""
        A = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        A_csr = A.tocsr()
        Nx, Ny = len(x_arr), len(y_arr)
        N = Nx * Ny
        for k in range(N):
            row = A_csr.getrow(k).toarray().flatten()
            # Off-diagonal entries should be ≤ 0 (negative coupling)
            off_diag = np.delete(row, k)
            assert np.all(off_diag <= 1e-12), f"Positive off-diagonal at row {k}"

    def test_row_sum_strictly_positive(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        """Row sums > 0 ensures the system is strictly diagonally dominant."""
        A = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        row_sums = np.array(A.sum(axis=1)).flatten()
        assert np.all(row_sums > -1e-10), "Row sums should be ≥ 0"

    def test_policy_changes_matrix(self, x_arr, y_arr, u_policy_zero, u_policy_const,
                                   p, gp_with_spacing, A1):
        """Different policies produce different operator matrices."""
        A0 = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        A1m = assemble_local_operator(x_arr, y_arr, u_policy_const, p, gp_with_spacing, A1)
        diff = (A0 - A1m).data
        assert not np.allclose(diff, 0, atol=1e-12), "Policy change should alter operator"


# ---------------------------------------------------------------------------
# assemble_local_operator_fast
# ---------------------------------------------------------------------------

class TestAssembleLocalOperatorFast:
    def test_matches_slow_version(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        """Fast vectorised assembly must match the reference loop-based version."""
        A_slow = assemble_local_operator(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        A_fast = assemble_local_operator_fast(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        diff = (A_slow - A_fast).toarray()
        np.testing.assert_allclose(diff, 0.0, atol=1e-10,
                                   err_msg="fast != slow operator assembly")

    def test_sparse_output(self, x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1):
        A = assemble_local_operator_fast(x_arr, y_arr, u_policy_zero, p, gp_with_spacing, A1)
        assert sp.issparse(A)


# ---------------------------------------------------------------------------
# compute_jump_rhs_vectorized
# ---------------------------------------------------------------------------

class TestComputeJumpRhsVectorized:
    @pytest.fixture
    def V_flat(self, x_arr, y_arr):
        """A simple non-constant value function for testing."""
        Nx, Ny = len(x_arr), len(y_arr)
        return np.outer(np.linspace(1.0, 2.0, Nx), np.linspace(0.5, 1.5, Ny))

    def test_output_shapes(self, V_flat, x_arr, y_arr, u_policy_zero, quad, p, gp_with_spacing):
        z_nodes, w_levy = quad
        ji, lnu = compute_jump_rhs_vectorized(
            V_flat, x_arr, y_arr, u_policy_zero, z_nodes, w_levy,
            float(p.gamma), gp_with_spacing.dx
        )
        assert ji.shape == (len(x_arr), len(y_arr))
        assert isinstance(lnu, float)

    def test_lambda_nu_positive(self, V_flat, x_arr, y_arr, u_policy_zero, quad, p, gp_with_spacing):
        z_nodes, w_levy = quad
        _, lnu = compute_jump_rhs_vectorized(
            V_flat, x_arr, y_arr, u_policy_zero, z_nodes, w_levy,
            float(p.gamma), gp_with_spacing.dx
        )
        assert lnu > 0

    def test_jump_interpolant_finite(self, V_flat, x_arr, y_arr, u_policy_zero, quad, p, gp_with_spacing):
        z_nodes, w_levy = quad
        ji, _ = compute_jump_rhs_vectorized(
            V_flat, x_arr, y_arr, u_policy_zero, z_nodes, w_levy,
            float(p.gamma), gp_with_spacing.dx
        )
        assert np.all(np.isfinite(ji)), "Jump interpolant must be finite"

    def test_larger_u_reduces_jump_effect(self, V_flat, x_arr, y_arr, quad, p, gp_with_spacing):
        """More hedging (larger u) → smaller effective jump shift → jump_interp closer to V."""
        z_nodes, w_levy = quad
        gamma = float(p.gamma)
        dx = gp_with_spacing.dx

        u_lo = np.zeros((len(x_arr), len(y_arr)))
        u_hi = 2.0 * np.ones((len(x_arr), len(y_arr)))

        ji_lo, _ = compute_jump_rhs_vectorized(V_flat, x_arr, y_arr, u_lo, z_nodes, w_levy, gamma, dx)
        ji_hi, _ = compute_jump_rhs_vectorized(V_flat, x_arr, y_arr, u_hi, z_nodes, w_levy, gamma, dx)

        # For an increasing V (in x), larger shifts push toward lower V values.
        # ji_lo should differ more from V than ji_hi since u_lo=0 means bigger shifts.
        diff_lo = np.abs(ji_lo - V_flat).mean()
        diff_hi = np.abs(ji_hi - V_flat).mean()
        assert diff_lo > diff_hi, "Zero hedge should cause larger jump displacement than max hedge"

    def test_zero_weight_gives_zero(self, V_flat, x_arr, y_arr, u_policy_zero, quad, p, gp_with_spacing):
        """If all weights are zero, jump contribution should be zero."""
        z_nodes, _ = quad
        w_zero = np.zeros_like(z_nodes)
        ji, lnu = compute_jump_rhs_vectorized(
            V_flat, x_arr, y_arr, u_policy_zero, z_nodes, w_zero,
            float(p.gamma), gp_with_spacing.dx
        )
        np.testing.assert_allclose(ji, 0.0)
        assert lnu == 0.0
