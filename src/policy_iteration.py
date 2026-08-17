"""
Howard policy iteration for the single-insurer catastrophe HJB.

Algorithm (per time step n, going backward from Nt-1 to 0):
  1. Initialise policy from the previous (later-time) step or from zero.
  2. Build the jump RHS from V^{n+1} (explicit treatment).
  3. Howard iteration:
     a. Assemble sparse matrix A(u^{(k)}) for the local PDE part.
     b. Solve A V^{(k)} = rhs using scipy.sparse.linalg.spsolve.
     c. Update policy: u^{(k+1)} = argmin_l H(x,y,V^{(k)}, u_l).
     d. Convergence check: max|u^{(k+1)} - u^{(k)}| ≤ 1e-7.
  4. Store V^n and u^n.

Boundary conditions: Neumann (ghost nodes clamped) in both x and y.
Control tie-breaking: smallest u_l among equal minimisers (monotonicity).

Custom implementation – Context7 found no library equivalent for
control-dependent nonlocal HJB with jump-diffusion generators.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hjb_operator import assemble_local_operator_fast, compute_jump_rhs_vectorized

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------
_HOWARD_MAX_ITER  = 30
_HOWARD_TOL_U     = 1e-7
_HOWARD_TOL_RESID = 1e-10
_LOG_EVERY_N      = 50       # log progress every N time steps


# ---------------------------------------------------------------------------
# Running and terminal costs
# ---------------------------------------------------------------------------

def _running_cost(x_arr: np.ndarray, y_arr: np.ndarray, u_grid: np.ndarray, p) -> np.ndarray:
    """Precompute f(x_i, y_j, u_l) for all (i, j, l).

    f(x,y,u) = chi*u²/2 + zeta*(exp(y)−1)_+^{m_pen} + omega*(x_crit−x)_+^{q_sol}

    Returns
    -------
    f_arr : (Nx, Ny, Nu)
    """
    chi    = float(getattr(p, 'chi',    0.04))
    zeta   = float(getattr(p, 'zeta',   0.50))
    omega  = float(getattr(p, 'omega',  4.00))
    x_crit = float(getattr(p, 'x_crit', 0.50))
    m_pen  = int(getattr(p, 'm_pen',    2))
    q_sol  = int(getattr(p, 'q_sol',    2))

    Nx, Ny, Nu = len(x_arr), len(y_arr), len(u_grid)

    surge = np.maximum(np.exp(y_arr) - 1.0, 0.0) ** m_pen   # (Ny,)
    solv  = np.maximum(x_crit - x_arr, 0.0) ** q_sol         # (Nx,)
    ctrl  = chi * u_grid**2 / 2.0                             # (Nu,)

    f = (ctrl[np.newaxis, np.newaxis, :]
         + zeta * surge[np.newaxis, :, np.newaxis]
         + omega * solv[:, np.newaxis, np.newaxis])            # (Nx, Ny, Nu)
    return f


def _terminal_cost(x_arr: np.ndarray, y_arr: np.ndarray, p) -> np.ndarray:
    """Compute g(x_i, y_j) = 2*(x_crit−x)_+² + 0.5*(exp(y)−1)_+²."""
    x_crit = float(getattr(p, 'x_crit', 0.50))
    g = (2.0 * np.maximum(x_crit - x_arr[:, np.newaxis], 0.0)**2
         + 0.5 * np.maximum(np.exp(y_arr[np.newaxis, :]) - 1.0, 0.0)**2)
    return g


# ---------------------------------------------------------------------------
# Lévy quadrature setup
# ---------------------------------------------------------------------------

def _build_levy_quadrature(
    p,
    gp,
    severity_family=None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build Gauss–Legendre quadrature nodes and Lévy-weighted weights.

    Parameters
    ----------
    severity_family : SeverityFamily or None
        When provided, uses ``severity_family.quadrature_weights(z_nodes)``
        instead of the default Lévy density from *p*.  This enables pluggable
        severity families for robustness experiments (exp_3).

    Returns
    -------
    z_nodes  : (Nz,)
    w_levy   : (Nz,) – positive weights = w_GL * nu(z)
    A1       : float  – first moment integral a(z) nu(dz)
    """
    from levy import gauss_legendre_nodes_weights, levy_density, compute_A_p

    Nz    = int(gp.Nz)
    z_max = float(gp.z_max)
    z_min = float(getattr(p, 'z_min', 0.05))

    z_nodes, w_gl = gauss_legendre_nodes_weights(Nz, a=z_min, b=z_max)

    if severity_family is not None:
        # Custom — use pluggable family's quadrature weights directly
        # severity_family.quadrature_weights must return nu(z)*w_GL-like weights
        w_levy = severity_family.quadrature_weights(z_nodes)
    else:
        nu_vals = levy_density(z_nodes, p)
        w_levy  = w_gl * nu_vals

    A1 = float(np.sum(z_nodes * w_levy))  # a(z)=z, so A1 = ∫ z ν(dz)
    return z_nodes, w_levy, A1


# ---------------------------------------------------------------------------
# Policy update: argmin over u_grid
# ---------------------------------------------------------------------------

def _update_policy(
    V_curr: np.ndarray,
    V_next: np.ndarray,
    f_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    lambda_nu_q: float,
    p,
    gp,
    A1: float,
) -> np.ndarray:
    """Return updated optimal policy index array (Nx, Ny) over u_grid.

    Minimises  f(u_l) + L_local^{u_l}[V_curr]_{i,j} + J^{u_l}[V_next]_{i,j}
    for each (i,j), where J^u = jump_interp^u − λ_ν V_next (compensated jump term).

    Tie-breaking: smallest u_l index among equal minimisers.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    Nu     = len(u_grid)
    Nz     = len(z_nodes)
    dx, dy = gp.dx, gp.dy

    r       = float(getattr(p, 'r',       0.03))
    pi_0    = float(getattr(p, 'pi_0',    0.08))
    chi_v   = float(getattr(p, 'chi',     0.04))
    gamma   = float(getattr(p, 'gamma',   1.00))
    sigma_X = float(getattr(p, 'sigma_X', 0.10))
    sigma_I = float(getattr(p, 'sigma_I', 0.20))
    kappa   = float(getattr(p, 'kappa',   7.07))
    vartheta = float(getattr(p, 'vartheta', 0.0))

    sx2 = sigma_X**2 / (2.0 * dx**2)
    sy2 = sigma_I**2 / (2.0 * dy**2)

    # Precompute y-direction (independent of u_l)
    ky  = kappa * (vartheta - y_arr)    # (Ny,)
    kyp = np.maximum(ky, 0.0)
    kym = np.minimum(ky, 0.0)
    c_yp = kyp / dy + sy2               # (Ny,)
    c_ym = (-kym) / dy + sy2            # (Ny,)

    # Shifted V_curr in y (Neumann)
    V_jp1 = np.empty_like(V_curr); V_jp1[:, :-1] = V_curr[:, 1:]; V_jp1[:, -1] = V_curr[:, -1]
    V_jm1 = np.empty_like(V_curr); V_jm1[:,  1:] = V_curr[:, :-1]; V_jm1[:, 0]  = V_curr[:,  0]
    V_ip1 = np.empty_like(V_curr); V_ip1[:-1, :] = V_curr[1:, :]; V_ip1[-1, :]  = V_curr[-1, :]
    V_im1 = np.empty_like(V_curr); V_im1[ 1:, :] = V_curr[:-1, :]; V_im1[ 0, :] = V_curr[  0, :]

    # Local y contribution (shape Nx, Ny), same for all u
    L_y = (c_yp[np.newaxis, :] * V_jp1
           + c_ym[np.newaxis, :] * V_jm1
           - (c_yp + c_ym)[np.newaxis, :] * V_curr)

    # x-diffusion contribution (same for all u)
    L_xdiff = sx2 * (V_ip1 + V_im1 - 2.0 * V_curr)

    exp_y = np.exp(y_arr)            # (Ny,)
    h_all = np.exp(-gamma * u_grid)  # (Nu,)
    i_idx = np.arange(Nx, dtype=np.float64)

    # obj[i,j,l] = f[i,j,l] - L_local_{ijl}[V_curr] - J^u_l[V_next]_{ij}
    obj = np.empty((Nx, Ny, Nu), dtype=np.float64)

    for l in range(Nu):
        u_l = float(u_grid[l])
        h_l = float(h_all[l])

        # Effective x-drift (Nx, Ny)
        tilde = exp_y[np.newaxis, :] * h_l * A1
        beta  = r * x_arr[:, np.newaxis] + pi_0 - chi_v * u_l**2 / 2.0 + tilde
        bp    = np.maximum(beta, 0.0)
        bm    = np.minimum(beta, 0.0)

        # Upwind x-drift (Nx, Ny)
        L_xdrift = (bp * (V_ip1 - V_curr) + bm * (V_curr - V_im1)) / dx

        L_local = L_xdrift + L_xdiff + L_y   # (Nx, Ny)

        # Jump term: sum_k w_k V_interp(x_i - ell_k, y_j) - lambda_nu * V_next_{ij}
        jump_w = np.zeros((Nx, Ny), dtype=np.float64)
        for j in range(Ny):
            exp_yj = float(exp_y[j])
            V_col  = V_next[:, j]
            delta  = exp_yj * z_nodes * h_l            # (Nz,)
            frac   = delta / dx
            i_lo_f = i_idx[:, np.newaxis] - frac[np.newaxis, :]  # (Nx, Nz)
            i_lo   = np.clip(np.floor(i_lo_f).astype(np.int32), 0, Nx - 1)
            i_hi   = np.clip(i_lo + 1, 0, Nx - 1)
            alpha  = np.clip(i_lo_f - np.floor(i_lo_f), 0.0, 1.0)
            v_int  = (1.0 - alpha) * V_col[i_lo] + alpha * V_col[i_hi]  # (Nx, Nz)
            jump_w[:, j] = v_int @ w_levy              # (Nx,)

        J_u = jump_w - lambda_nu_q * V_next            # (Nx, Ny)
        obj[:, :, l] = f_arr[:, :, l] + L_local + J_u

    # argmin with tie-breaking (smallest l = smallest u)
    new_idx = np.argmin(obj, axis=2)                   # (Nx, Ny)
    return new_idx


# ---------------------------------------------------------------------------
# Single time-step Howard policy iteration
# ---------------------------------------------------------------------------

def _solve_one_step(
    V_next: np.ndarray,
    u_idx_init: np.ndarray,
    f_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    p,
    gp,
    A1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Howard policy iteration for a single backward time step.

    Parameters
    ----------
    V_next    : (Nx, Ny) – value function at time n+1
    u_idx_init: (Nx, Ny) – initial policy indices (into u_grid)
    f_arr     : (Nx, Ny, Nu) – precomputed running costs

    Returns
    -------
    V_curr  : (Nx, Ny) – value function at time n
    u_idx   : (Nx, Ny) – optimal policy indices at time n
    """
    Nx, Ny = V_next.shape
    N      = Nx * Ny
    inv_dt = 1.0 / gp.dt

    # Pre-compute jump RHS (depends on policy through u_policy floats)
    # We will recompute inside the Howard loop for each u update.
    lambda_nu_q = float(np.sum(w_levy))

    u_idx = u_idx_init.copy()

    for hw_iter in range(_HOWARD_MAX_ITER):
        u_policy = u_grid[u_idx]    # (Nx, Ny) float values

        # Compute jump RHS for current policy
        jump_interp, _ = compute_jump_rhs_vectorized(
            V_next, x_arr, y_arr, u_policy, z_nodes, w_levy,
            float(getattr(p, 'gamma', 1.0)), gp.dx,
        )

        # RHS of linear system:  A V^n = rhs
        # A = (1/dt + δ)I − L_local^u,  L_jump^u V^{n+1} = jump_interp − λ V^{n+1}
        # ⟹ rhs = V^{n+1}*(1/dt − λ) + jump_interp + f_{ij}(u_ij)
        f_curr = f_arr[np.arange(Nx)[:, None],
                       np.arange(Ny)[None, :],
                       u_idx]                           # (Nx, Ny)
        rhs_2d = (V_next * (inv_dt - lambda_nu_q)
                  + jump_interp
                  + f_curr)                             # (Nx, Ny)
        rhs = rhs_2d.ravel()                            # (N,)

        # Assemble local operator matrix
        A = assemble_local_operator_fast(
            x_arr, y_arr, u_policy, p, gp, A1,
        )

        # Linear solve
        V_flat, info = spla.gmres(A, rhs, rtol=_HOWARD_TOL_RESID, maxiter=1000)
        if info != 0:
            # Fall back to direct solve
            try:
                V_flat = spla.spsolve(A, rhs)
            except Exception:
                V_flat = np.linalg.lstsq(A.toarray(), rhs, rcond=None)[0]

        V_curr = V_flat.reshape(Nx, Ny)

        # Policy update
        new_idx = _update_policy(
            V_curr, V_next, f_arr,
            x_arr, y_arr, u_grid,
            z_nodes, w_levy, lambda_nu_q,
            p, gp, A1,
        )

        delta_u = np.max(np.abs(u_grid[new_idx] - u_policy))
        if delta_u <= _HOWARD_TOL_U:
            u_idx = new_idx
            break
        u_idx = new_idx

    return V_curr, u_idx


# ---------------------------------------------------------------------------
# Main solver entry point
# ---------------------------------------------------------------------------

def solve_hjb(
    p,
    gp,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    store_full: bool = True,
    mfg_f_extra: np.ndarray | None = None,
    severity_family=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the HJB equation backward in time via Howard policy iteration.

    Parameters
    ----------
    p         : ModelParams  – calibration parameters.
    gp        : GridParams   – grid parameters (dx, dy, dt must be set).
    x_arr     : (Nx,) float  – surplus grid.
    y_arr     : (Ny,) float  – log-exposure grid.
    u_grid    : (Nu,) float  – discrete control values in [0, 2].
    store_full: bool         – if True, store all time slices; else only t=0.
    mfg_f_extra: (Nt, Nx, Ny) or None – additional running cost from MFG
                  coupling F(t,(x,y),m_t) added to f at each time step.
    severity_family : SeverityFamily or None
                  If provided, replaces the default Lévy intensity with a
                  pluggable severity family (exp_3 robustness checks).

    Returns
    -------
    V        : (Nt+1, Nx, Ny) – value function; V[0] = V(t=0, ·, ·).
    u_policy : (Nt+1, Nx, Ny) – optimal policy (float values); u_policy[0]
               is the policy at t=0.  u_policy[Nt] is zero (terminal).

    Notes
    -----
    Time ordering: index 0 → t=0 (initial), index Nt → t=T (terminal).
    The backward solve fills indices Nt, Nt-1, ..., 0 in order.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    Nt     = int(gp.Nt)
    Nu     = len(u_grid)

    logger.info('solve_hjb: Nx=%d Ny=%d Nt=%d Nu=%d', Nx, Ny, Nt, Nu)

    # Build Lévy quadrature (may use pluggable severity_family)
    z_nodes, w_levy, A1 = _build_levy_quadrature(p, gp, severity_family=severity_family)
    lambda_nu_q = float(np.sum(w_levy))
    logger.debug('A1=%.6f  lambda_nu_q=%.6f', A1, lambda_nu_q)

    # Running and terminal costs
    f_arr = _running_cost(x_arr, y_arr, u_grid, p)         # (Nx, Ny, Nu)
    V_term = _terminal_cost(x_arr, y_arr, p)               # (Nx, Ny)

    # Allocate output
    V        = np.empty((Nt + 1, Nx, Ny), dtype=np.float64)
    u_out    = np.zeros((Nt + 1, Nx, Ny), dtype=np.float64)

    V[Nt]    = V_term
    u_out[Nt] = 0.0   # terminal: no control decision needed

    # Backward sweep
    u_idx = np.zeros((Nx, Ny), dtype=np.int32)  # initial policy index

    for n in range(Nt - 1, -1, -1):
        V_next = V[n + 1]

        # Add MFG coupling if provided
        f_step = f_arr
        if mfg_f_extra is not None:
            # mfg_f_extra[n] shape (Nx, Ny) → broadcast to (Nx, Ny, Nu)
            f_step = f_arr + mfg_f_extra[n, :, :, np.newaxis]

        V_curr, u_idx = _solve_one_step(
            V_next, u_idx, f_step,
            x_arr, y_arr, u_grid,
            z_nodes, w_levy, p, gp, A1,
        )

        # Always write V[n] so that V[n+1] on the next backward step is valid.
        # When store_full=False, only V[0] is documented as meaningful, but
        # writing every slice costs nothing (memory is already allocated) and
        # avoids reading uninitialised np.empty entries.
        V[n] = V_curr
        u_out[n] = u_grid[u_idx]

        if (Nt - 1 - n) % _LOG_EVERY_N == 0:
            logger.info('  t-step %d/%d  V_max=%.4f  u_max=%.3f',
                        Nt - 1 - n, Nt, float(np.max(V_curr)), float(np.max(u_out[n])))

    return V, u_out
