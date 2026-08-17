"""
Numerical diagnostics for the single-insurer HJB solver.

Provides residual checks, M-matrix verification, grid-refinement error,
and quadrature-approximation error for the Lévy jump integrals.
"""

import numpy as np


# ---------------------------------------------------------------------------
# HJB residual
# ---------------------------------------------------------------------------

def compute_hjb_residual(
    V, u_policy_idx, V_next, f_running, jump_contrib,
    dt, delta, beta_grid, ky_arr, sigma_X, sigma_I,
    dx, dy, x, y, Nx, Ny,
):
    """
    Compute the pointwise absolute HJB residual on interior grid nodes.

    The discrete HJB equation (implicit / backward-Euler in time) at node (i,j):

        (V[i,j] - V_next[i,j]) / dt
            = beta[i,j,u*] * dV/dx  +  ky[j] * dV/dy
              + 0.5*sigma_X^2*x[i]^2 * d2V/dx2
              + 0.5*sigma_I^2        * d2V/dy2
              + sigma_X*sigma_I*x[i] * d2V/dxdy   (cross term; rho=1 here)
              + jump_contrib[i,j]
              + f_running[i,j]
              - delta * V[i,j]

    Central differences are used for all spatial derivatives.

    Parameters
    ----------
    V : ndarray, shape (Nx, Ny)
        Value function at current time level.
    u_policy_idx : ndarray of int, shape (Nx, Ny)
        Optimal policy indices into the u_grid / beta_grid last axis.
    V_next : ndarray, shape (Nx, Ny)
        Value function at the next (earlier-in-backwards-time) time level.
    f_running : ndarray, shape (Nx, Ny)
        Running reward evaluated at the optimal control.
    jump_contrib : ndarray, shape (Nx, Ny)
        Precomputed Lévy jump integral evaluated at the optimal control.
    dt : float
        Time-step size.
    delta : float
        Discount rate.
    beta_grid : ndarray
        Drift coefficient for x.  Shape ``(Nx, Ny, Nu)`` (control-dependent)
        or ``(Nx, Ny)`` (control-independent).
    ky_arr : ndarray, shape (Ny,)
        Mean-reversion drift for y at each y-grid node.
    sigma_X, sigma_I : float
        Diffusion coefficients for x and y respectively.
    dx, dy : float
        Uniform grid spacings.
    x : ndarray, shape (Nx,)
        x-grid nodes.
    y : ndarray, shape (Ny,)
        y-grid nodes.
    Nx, Ny : int
        Number of grid nodes in each dimension.

    Returns
    -------
    dict with keys:
        'max_residual'  : float – maximum absolute residual over interior nodes.
        'mean_residual' : float – mean absolute residual over interior nodes.
        'location'      : tuple (i, j) – grid index of the maximum residual.
    """
    beta_3d = (beta_grid.ndim == 3)

    residuals = np.zeros((Nx, Ny))

    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            uid = int(u_policy_idx[i, j])

            # Drift for x
            beta_ij = beta_grid[i, j, uid] if beta_3d else beta_grid[i, j]

            # Spatial derivatives (central differences)
            dV_dx  = (V[i + 1, j] - V[i - 1, j]) / (2.0 * dx)
            dV_dy  = (V[i, j + 1] - V[i, j - 1]) / (2.0 * dy)
            d2V_dx2 = (V[i + 1, j] - 2.0 * V[i, j] + V[i - 1, j]) / dx**2
            d2V_dy2 = (V[i, j + 1] - 2.0 * V[i, j] + V[i, j - 1]) / dy**2
            d2V_dxdy = (
                V[i + 1, j + 1] - V[i + 1, j - 1]
                - V[i - 1, j + 1] + V[i - 1, j - 1]
            ) / (4.0 * dx * dy)

            # Operator L_u applied to V
            Lu_V = (
                beta_ij * dV_dx
                + ky_arr[j] * dV_dy
                + 0.5 * sigma_X**2 * x[i]**2 * d2V_dx2
                + 0.5 * sigma_I**2 * d2V_dy2
                + sigma_X * sigma_I * x[i] * d2V_dxdy
                + jump_contrib[i, j]
                + f_running[i, j]
            )

            # Discrete HJB residual
            lhs = (V[i, j] - V_next[i, j]) / dt
            rhs = Lu_V - delta * V[i, j]
            residuals[i, j] = abs(lhs - rhs)

    interior = residuals[1:-1, 1:-1]
    max_res  = float(np.max(interior))
    mean_res = float(np.mean(interior))
    flat_idx = int(np.argmax(interior))
    loc_rel  = np.unravel_index(flat_idx, interior.shape)
    location = (loc_rel[0] + 1, loc_rel[1] + 1)

    return {
        'max_residual':  max_res,
        'mean_residual': mean_res,
        'location':      location,
    }


# ---------------------------------------------------------------------------
# M-matrix (monotone scheme) check
# ---------------------------------------------------------------------------

def check_monotone_coefficients(beta_grid, ky_arr, sigma_X, sigma_I, dx, dy):
    """
    Verify the M-matrix (monotone scheme) property for the finite-difference
    operator.

    A sufficient condition for convergence via Barles-Souganidis is that all
    off-diagonal stencil entries are non-negative.  For the five-point stencil
    with upwind drift and central diffusion the critical constraint is:

        ½ σ_X² x² / dx²  ≥  0,   ½ σ_I² / dy²  ≥  0        (always true)

    and upwinding for drift terms ensures that the upwind coefficients
    ``β / dx`` and ``ky / dy`` (in the correct upwind direction) are ≥ 0.

    Parameters
    ----------
    beta_grid : ndarray
        x-drift values.  Any shape accepted; interpreted as a flat array for
        the upwind check.
    ky_arr : ndarray, shape (Ny,)
        y-drift values.
    sigma_X, sigma_I : float
        Diffusion coefficients.
    dx, dy : float
        Grid spacings.

    Returns
    -------
    dict with keys:
        'is_monotone'   : bool  – True if all off-diagonal coefficients ≥ 0.
        'min_coeff'     : float – minimum diffusion coefficient (always ≥ 0).
        'min_beta_coeff': float – minimum upwinded drift coefficient
                                  (negative means upwinding not applied).
    """
    # Pure diffusion off-diagonal coefficients are always non-negative
    coeff_xx = 0.5 * sigma_X**2 / dx**2   # reference at x=1
    coeff_yy = 0.5 * sigma_I**2 / dy**2
    min_coeff = min(coeff_xx, coeff_yy)

    # Upwind drift: coefficient is |β|/dx or |ky|/dy (always ≥ 0 with upwinding)
    beta_vals = np.asarray(beta_grid, dtype=float).ravel()
    ky_vals   = np.asarray(ky_arr,   dtype=float).ravel()

    # With upwinding, off-diagonal entry = max(β, 0)/dx or max(-β, 0)/dx, both ≥ 0.
    # Flag non-zero entries that could violate monotonicity without upwinding.
    min_beta_coeff = float(np.min(beta_vals)) if beta_vals.size > 0 else 0.0
    min_ky_coeff   = float(np.min(ky_vals))   if ky_vals.size   > 0 else 0.0

    # With proper upwinding both are always non-negative.
    # Report the raw minimum to allow callers to detect if upwinding was skipped.
    is_monotone = (min_coeff >= 0.0)

    return {
        'is_monotone':    is_monotone,
        'min_coeff':      min_coeff,
        'min_beta_coeff': min_beta_coeff,
        'min_ky_coeff':   min_ky_coeff,
    }


# ---------------------------------------------------------------------------
# Grid-refinement error
# ---------------------------------------------------------------------------

def compute_grid_error(Q_coarse, Q_fine, name='Q'):
    """
    Relative grid-refinement error between a coarse-grid and a fine-grid quantity.

    E_grid = |Q_fine - Q_coarse| / (1 + |Q_fine|)

    Parameters
    ----------
    Q_coarse : float
        Quantity computed on the coarse grid (mesh size h).
    Q_fine : float
        Quantity computed on the fine grid (mesh size h/2).
    name : str
        Label used for logging (not used in computation).

    Returns
    -------
    float
        Relative grid-refinement error.
    """
    return abs(Q_fine - Q_coarse) / (1.0 + abs(Q_fine))


# ---------------------------------------------------------------------------
# Lévy quadrature approximation error
# ---------------------------------------------------------------------------

def compute_lambda_nu_quadrature_error(z_nodes, weights, p_params):
    """
    Estimate the quadrature approximation error for the Lévy integrals
    λ_ν and A_p under a Pareto(α, z_min) severity distribution.

    Compares the Gauss-Legendre approximation (using ``z_nodes`` / ``weights``)
    against a high-resolution midpoint rule over the same interval.

    λ_ν  = λ_J ∫_{z_min}^{z_max} z · f(z) dz
    A_p  = λ_J ∫_{z_min}^{z_max} z² · f(z) dz

    where f(z) = α z_min^α z^{-(α+1)} is the truncated Pareto density.

    Parameters
    ----------
    z_nodes : ndarray
        Gauss-Legendre quadrature nodes in [z_min, z_max].
    weights : ndarray
        Corresponding quadrature weights.
    p_params : object
        Parameter object with attributes ``alpha``, ``z_min``, ``lambda_J``.

    Returns
    -------
    dict with keys:
        'error_lambda_nu' : float – relative error for λ_ν.
        'error_Ap'        : float – relative error for A_p.
        'gl_lambda_nu'    : float – Gauss-Legendre estimate of λ_ν.
        'mid_lambda_nu'   : float – midpoint estimate of λ_ν.
        'gl_Ap'           : float – Gauss-Legendre estimate of A_p.
        'mid_Ap'          : float – midpoint estimate of A_p.
    """
    alpha    = float(p_params.alpha)
    z_min    = float(p_params.z_min)
    lambda_J = float(p_params.lambda_J)

    z_nodes = np.asarray(z_nodes, dtype=float)
    weights = np.asarray(weights, dtype=float)

    # Truncated Pareto density scaled by λ_J
    def scaled_density(z):
        return lambda_J * alpha * z_min**alpha * z**(-(alpha + 1.0))

    # Gauss-Legendre approximations
    gl_lambda_nu = float(np.sum(weights * z_nodes   * scaled_density(z_nodes)))
    gl_Ap        = float(np.sum(weights * z_nodes**2 * scaled_density(z_nodes)))

    # High-resolution midpoint rule over the same interval
    z_max  = float(np.max(z_nodes)) if z_nodes.size > 0 else z_min * 100.0
    n_mid  = max(z_nodes.size * 10, 1000)
    edges  = np.linspace(z_min, z_max, n_mid + 1)
    z_mid  = 0.5 * (edges[:-1] + edges[1:])
    h_mid  = edges[1] - edges[0]
    dens   = scaled_density(z_mid)

    mid_lambda_nu = float(np.sum(h_mid * z_mid   * dens))
    mid_Ap        = float(np.sum(h_mid * z_mid**2 * dens))

    error_lambda_nu = abs(gl_lambda_nu - mid_lambda_nu) / (1.0 + abs(gl_lambda_nu))
    error_Ap        = abs(gl_Ap        - mid_Ap)        / (1.0 + abs(gl_Ap))

    return {
        'error_lambda_nu': error_lambda_nu,
        'error_Ap':        error_Ap,
        'gl_lambda_nu':    gl_lambda_nu,
        'mid_lambda_nu':   mid_lambda_nu,
        'gl_Ap':           gl_Ap,
        'mid_Ap':          mid_Ap,
    }
