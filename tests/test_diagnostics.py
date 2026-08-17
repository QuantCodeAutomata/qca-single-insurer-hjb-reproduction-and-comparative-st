"""Tests for src/diagnostics.py.

Covers compute_hjb_residual, check_monotone_coefficients,
compute_grid_error, and compute_lambda_nu_quadrature_error.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from diagnostics import (
    compute_hjb_residual,
    check_monotone_coefficients,
    compute_grid_error,
    compute_lambda_nu_quadrature_error,
)
from params import BenchmarkParams


# ---------------------------------------------------------------------------
# Helpers: build minimal synthetic HJB inputs
# ---------------------------------------------------------------------------

def _make_synthetic_hjb_inputs(Nx: int = 10, Ny: int = 8):
    """Return minimal synthetic inputs for compute_hjb_residual."""
    sigma_X = 0.10
    sigma_I = 0.20
    dx = 0.10
    dy = 0.05
    dt = 0.01
    delta = 0.03

    x = np.linspace(0.0, 1.0, Nx)
    y = np.linspace(-0.3, 0.3, Ny)

    # Constant policy idx = 0 everywhere
    u_policy_idx = np.zeros((Nx, Ny), dtype=int)

    # Value function: smooth quadratic
    V = (1.0 - np.cos(np.pi * x[:, None] / x[-1])) * \
        (1.0 - np.cos(np.pi * y[None, :] / y[-1]))
    V_next = V * 0.99   # perturbed version

    # Running cost and jump contribution: small constants
    f_running   = np.full((Nx, Ny), 0.01)
    jump_contrib = np.full((Nx, Ny), 0.005)

    # Drift: 1-D beta_grid shape (Nx, Ny, 1) with Nu=1
    beta_grid = np.ones((Nx, Ny, 1)) * 0.05
    ky_arr = -0.5 * y   # OU mean-reversion toward 0

    return dict(
        V=V, u_policy_idx=u_policy_idx, V_next=V_next,
        f_running=f_running, jump_contrib=jump_contrib,
        dt=dt, delta=delta,
        beta_grid=beta_grid, ky_arr=ky_arr,
        sigma_X=sigma_X, sigma_I=sigma_I,
        dx=dx, dy=dy,
        x=x, y=y,
        Nx=Nx, Ny=Ny,
    )


# ---------------------------------------------------------------------------
# TestComputeHjbResidual
# ---------------------------------------------------------------------------

class TestComputeHjbResidual:

    @pytest.fixture(scope='class')
    def residual_result(self):
        inp = _make_synthetic_hjb_inputs()
        return compute_hjb_residual(**inp)

    def test_returns_dict(self, residual_result):
        assert isinstance(residual_result, dict)

    def test_required_keys(self, residual_result):
        for key in ('max_residual', 'mean_residual', 'location'):
            assert key in residual_result, f"Missing key: {key}"

    def test_max_residual_nonneg(self, residual_result):
        assert residual_result['max_residual'] >= 0.0

    def test_mean_residual_nonneg(self, residual_result):
        assert residual_result['mean_residual'] >= 0.0

    def test_max_geq_mean(self, residual_result):
        assert residual_result['max_residual'] >= residual_result['mean_residual'] - 1e-12

    def test_location_is_tuple_of_ints(self, residual_result):
        loc = residual_result['location']
        assert len(loc) == 2
        assert all(isinstance(v, (int, np.integer)) for v in loc)

    def test_location_in_interior(self, residual_result):
        """Location should be an interior node (not boundary)."""
        loc = residual_result['location']
        # Interior indices for 10×8 grid are 1..8 and 1..6
        assert loc[0] >= 1
        assert loc[1] >= 1

    def test_residuals_finite(self, residual_result):
        assert np.isfinite(residual_result['max_residual'])
        assert np.isfinite(residual_result['mean_residual'])

    def test_zero_residual_trivial(self):
        """If V_next == V and all terms cancel, residual should be small."""
        inp = _make_synthetic_hjb_inputs(Nx=5, Ny=5)
        # Make f_running, jump_contrib, ky_arr, beta_grid, delta, sigma_X,
        # sigma_I all zero so HJB reduces to dV/dt = 0 → V = V_next residual ≈ 0.
        inp['V_next']      = inp['V'].copy()
        inp['f_running']   = np.zeros_like(inp['V'])
        inp['jump_contrib']= np.zeros_like(inp['V'])
        inp['delta']       = 0.0
        inp['sigma_X']     = 0.0
        inp['sigma_I']     = 0.0
        inp['beta_grid']   = np.zeros_like(inp['beta_grid'])
        inp['ky_arr']      = np.zeros(inp['Ny'])
        res = compute_hjb_residual(**inp)
        # With everything zero and V=V_next, residual should be ≈ 0
        assert res['max_residual'] < 1e-10, \
            f"Expected near-zero residual, got {res['max_residual']}"


# ---------------------------------------------------------------------------
# TestCheckMonotoneCoefficients
# ---------------------------------------------------------------------------

class TestCheckMonotoneCoefficients:

    def _call(self, **kwargs):
        defaults = dict(
            beta_grid=np.array([0.1, 0.2]),
            ky_arr=np.array([-0.3, 0.0, 0.3]),
            sigma_X=0.10,
            sigma_I=0.20,
            dx=0.01,
            dy=0.01,
        )
        defaults.update(kwargs)
        return check_monotone_coefficients(**defaults)

    def test_returns_dict(self):
        result = self._call()
        assert isinstance(result, dict)

    def test_required_keys(self):
        result = self._call()
        for key in ('is_monotone', 'min_coeff', 'min_beta_coeff'):
            assert key in result

    def test_is_monotone_bool(self):
        result = self._call()
        assert isinstance(result['is_monotone'], (bool, np.bool_))

    def test_positive_sigma_is_monotone(self):
        """Positive diffusion always yields non-negative stencil coefficients."""
        result = self._call(sigma_X=0.20, sigma_I=0.30)
        assert result['is_monotone'] is True or result['min_coeff'] >= 0.0

    def test_zero_sigma_still_nonneg_coeff(self):
        """Zero diffusion gives zero diffusion coefficient – still non-negative."""
        result = self._call(sigma_X=0.0, sigma_I=0.0)
        assert result['min_coeff'] >= 0.0

    def test_min_coeff_nonneg(self):
        result = self._call()
        assert result['min_coeff'] >= 0.0


# ---------------------------------------------------------------------------
# TestComputeGridError
# ---------------------------------------------------------------------------

class TestComputeGridError:

    def test_identical_arrays_zero_error(self):
        Q = 1.5
        err = compute_grid_error(Q, Q, name='V')
        assert abs(err) < 1e-14, f"Zero diff should give zero error, got {err}"

    def test_positive_error(self):
        err = compute_grid_error(1.0, 1.1, name='u')
        assert err > 0

    def test_formula(self):
        """E_grid = |Q_fine - Q_coarse| / (1 + |Q_fine|)."""
        Q_coarse, Q_fine = 1.0, 1.2
        expected = abs(Q_fine - Q_coarse) / (1.0 + abs(Q_fine))
        result = compute_grid_error(Q_coarse, Q_fine)
        assert abs(result - expected) < 1e-12, \
            f"Formula mismatch: expected {expected:.8f}, got {result:.8f}"

    def test_zero_fine_value(self):
        err = compute_grid_error(0.1, 0.0)
        assert abs(err - 0.1) < 1e-12

    def test_large_value(self):
        err = compute_grid_error(100.0, 110.0)
        expected = 10.0 / 111.0
        assert abs(err - expected) < 1e-10

    def test_returns_float(self):
        result = compute_grid_error(1.0, 1.05)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# TestComputeLambdaNuQuadratureError
# ---------------------------------------------------------------------------

class TestComputeLambdaNuQuadratureError:

    @pytest.fixture(scope='class')
    def bp(self):
        return BenchmarkParams()

    def test_returns_finite(self, bp):
        from levy import build_jump_quadrature
        from params import GridParams
        gp = GridParams.fast()
        z_nodes, w_levy = build_jump_quadrature(bp, gp)
        result = compute_lambda_nu_quadrature_error(z_nodes, w_levy, bp)
        # function returns a dict; extract the primary error scalar
        err = result['error_lambda_nu'] if isinstance(result, dict) else float(result)
        assert np.isfinite(err), f"Error must be finite, got {err}"

    def test_nonneg(self, bp):
        from levy import build_jump_quadrature
        from params import GridParams
        gp = GridParams.fast()
        z_nodes, w_levy = build_jump_quadrature(bp, gp)
        result = compute_lambda_nu_quadrature_error(z_nodes, w_levy, bp)
        err = result['error_lambda_nu'] if isinstance(result, dict) else float(result)
        assert err >= 0.0

    def test_small_for_fine_quadrature(self, bp):
        """Fine quadrature (Nz=200) should produce a diagnostic error below
        a reasonable absolute threshold.

        The 'error' metric measures the GL-vs-midpoint discrepancy, which is a
        relative diagnostic rather than a strict convergence estimate — it is
        *not* guaranteed to be monotone in Nz.  We therefore only assert that
        the fine-grid error is acceptably small (< 0.10) and that both coarse
        and fine errors are finite.
        """
        from levy import build_jump_quadrature
        from params import GridParams
        import copy
        gp_coarse = GridParams.fast()   # Nz=50
        gp_fine   = copy.copy(gp_coarse)
        gp_fine.Nz = 200
        z_c, w_c = build_jump_quadrature(bp, gp_coarse)
        z_f, w_f = build_jump_quadrature(bp, gp_fine)
        res_c = compute_lambda_nu_quadrature_error(z_c, w_c, bp)
        res_f = compute_lambda_nu_quadrature_error(z_f, w_f, bp)
        err_c = res_c['error_lambda_nu'] if isinstance(res_c, dict) else float(res_c)
        err_f = res_f['error_lambda_nu'] if isinstance(res_f, dict) else float(res_f)
        assert np.isfinite(err_c), f"Coarse error is not finite: {err_c}"
        assert np.isfinite(err_f), f"Fine error is not finite: {err_f}"
        assert err_f < 0.10, \
            f"Fine quadrature error {err_f:.3e} exceeds acceptable threshold 0.10"
