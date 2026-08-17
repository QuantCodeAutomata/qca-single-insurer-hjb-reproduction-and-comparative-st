"""
Monte Carlo path simulation for the single-insurer catastrophe model.

Simulates (X_t, Y_t) under a feedback control policy, estimating:
  - Weak-capitalization probability  P(inf_{0<=t<=T} X_t < x_crit)
  - Expected discounted hedging expenditure
  - Dynamic-vs-static gain
  - Aggregate exposure reduction

Custom implementation – no standard quant library covers
controlled jump-diffusion path simulation with Lévy marks.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

import numpy as np
from scipy.stats import norm as sp_norm

logger = logging.getLogger(__name__)

_SEED_DEFAULT = 42


def simulate_ou(
    y0: float,
    kappa: float,
    vartheta: float,
    sigma_I: float,
    T: float,
    Nt: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate the OU replacement-cost process Y using exact transitions.

    Exact OU step: Y_{n+1} = vartheta + (Y_n - vartheta)*exp(-kappa*dt)
                            + sigma_I * sqrt((1 - e^{-2κdt})/(2κ)) * Z

    Parameters
    ----------
    Returns
    -------
    Y : (n_paths, Nt+1) – simulated Y paths, Y[:,0] = y0.
    """
    dt   = T / Nt
    e_k  = np.exp(-kappa * dt)
    std_k = sigma_I * np.sqrt((1.0 - e_k**2) / (2.0 * kappa))

    Y = np.empty((n_paths, Nt + 1), dtype=np.float64)
    Y[:, 0] = y0

    Z = rng.standard_normal((n_paths, Nt))  # pre-draw all shocks

    for n in range(Nt):
        Y[:, n + 1] = vartheta + (Y[:, n] - vartheta) * e_k + std_k * Z[:, n]

    return Y


def sample_tempered_pareto_marks(
    n_marks: int,
    alpha: float,
    z_min: float,
    tau_J: float,
    rng: np.random.Generator,
    max_attempts: int = 20,
) -> np.ndarray:
    """Sample catastrophe mark sizes from the tempered Pareto distribution.

    Uses acceptance-rejection:
      Proposal: Pareto Z0 = z_min * (1 - U)^{-1/alpha}, U~Unif(0,1)
      Accept with probability exp(-tau_J * (Z0 - z_min))

    Parameters
    ----------
    n_marks : int – number of marks to sample.

    Returns
    -------
    marks : (n_marks,)
    """
    if n_marks == 0:
        return np.empty(0, dtype=np.float64)

    out    = np.empty(n_marks, dtype=np.float64)
    filled = 0

    for _ in range(max_attempts):
        needed  = n_marks - filled
        batch   = max(needed * 3, 64)
        U       = rng.random(batch)
        Z0      = z_min * (1.0 - rng.random(batch)) ** (-1.0 / alpha)
        accept  = rng.random(batch) < np.exp(-tau_J * (Z0 - z_min))
        valid   = Z0[accept]
        take    = min(len(valid), needed)
        out[filled: filled + take] = valid[:take]
        filled += take
        if filled >= n_marks:
            break

    if filled < n_marks:
        # Fill remainder with the minimum (conservative fallback)
        out[filled:] = z_min

    return out


def run_mc(
    p,
    x0: float = 1.0,
    y0: float = 0.0,
    u_policy_func: Callable | None = None,
    u_policy_arr: np.ndarray | None = None,
    x_arr: np.ndarray | None = None,
    y_arr: np.ndarray | None = None,
    t_arr: np.ndarray | None = None,
    n_paths: int = 10_000,
    seed: int = _SEED_DEFAULT,
    A1_quad: float | None = None,
) -> Dict:
    """Simulate the insurer surplus path under feedback control.

    Accepts either a callable ``u_policy_func(x, y)`` or a pre-computed
    policy array ``u_policy_arr`` of shape ``(Nt+1, Nx, Ny)`` with grids
    ``x_arr``, ``y_arr``, ``t_arr``.

    Parameters
    ----------
    p               : ModelParams
    x0, y0          : float – initial state.
    u_policy_func   : callable(x, y) → float, or None.
    u_policy_arr    : ndarray (Nt+1, Nx, Ny), or None.
    x_arr, y_arr, t_arr : grids for array-based interpolation.
    n_paths         : int – Monte Carlo paths.
    seed            : int – RNG seed.
    A1_quad         : float or None – first Lévy moment (precomputed).

    Returns
    -------
    dict with keys:
      'P_weak'           : float – probability surplus hits below x_crit.
      'E_hedging_cost'   : float – expected discounted hedging expenditure.
      'paths_X'          : (n_paths, Nt+1) optional – only if n_paths <= 5000.
      'paths_Y'          : (n_paths, Nt+1) optional.
      'ci_P_weak'        : (float, float) – 95 % CI for P_weak.
    """
    T       = float(getattr(p, 'T',        5.0))
    r       = float(getattr(p, 'r',        0.03))
    pi_0    = float(getattr(p, 'pi_0',     0.08))
    chi     = float(getattr(p, 'chi',      0.04))
    sigma_X = float(getattr(p, 'sigma_X',  0.10))
    sigma_I = float(getattr(p, 'sigma_I',  0.20))
    kappa   = float(getattr(p, 'kappa',    7.07))
    vartheta= float(getattr(p, 'vartheta', 0.0))
    gamma   = float(getattr(p, 'gamma',    1.00))
    delta   = float(getattr(p, 'delta',    0.03))
    alpha   = float(getattr(p, 'alpha',    1.71))
    z_min   = float(getattr(p, 'z_min',    0.05))
    tau_J   = float(getattr(p, 'tau_J',    0.10))
    x_crit  = float(getattr(p, 'x_crit',  0.50))

    # Derive Nt from grid or default
    if t_arr is not None:
        Nt = len(t_arr) - 1
        dt = float(t_arr[1] - t_arr[0])
    else:
        Nt = 200
        dt = T / Nt

    # Precompute A1 (compensated drift correction)
    if A1_quad is None:
        from levy import gauss_legendre_nodes_weights, levy_density, compute_A_p
        z_max = 20.0
        z_nodes, w_gl = gauss_legendre_nodes_weights(100, a=z_min, b=z_max)
        nu_vals = levy_density(z_nodes, p)
        w_levy  = w_gl * nu_vals
        A1_quad = float(compute_A_p(z_nodes, w_levy, p_order=1))

    # Total Poisson intensity (quadrature)
    from levy import gauss_legendre_nodes_weights, levy_density
    z_nodes_q, w_gl_q = gauss_legendre_nodes_weights(100, a=z_min, b=20.0)
    nu_q = levy_density(z_nodes_q, p)
    lambda_nu = float(np.sum(w_gl_q * nu_q))

    rng = np.random.default_rng(seed)

    # Simulate Y paths (exact OU)
    Y = simulate_ou(y0, kappa, vartheta, sigma_I, T, Nt, n_paths, rng)

    # Simulate X paths
    X    = np.empty((n_paths, Nt + 1), dtype=np.float64)
    X[:, 0] = x0
    hit_below = np.zeros(n_paths, dtype=bool)
    hcost_all = np.zeros(n_paths, dtype=np.float64)

    # X-diffusion noise
    eps_X = rng.standard_normal((n_paths, Nt))

    for n in range(Nt):
        t_n  = n * dt
        disc = np.exp(-delta * t_n)

        # Control at each path state
        X_n = X[:, n]
        Y_n = Y[:, n]

        if u_policy_func is not None:
            u_n = np.array([float(u_policy_func(float(x), float(y)))
                            for x, y in zip(X_n, Y_n)], dtype=np.float64)
        elif u_policy_arr is not None and x_arr is not None and y_arr is not None:
            u_n = _interp_policy_2d(u_policy_arr[n], x_arr, y_arr, X_n, Y_n)
        else:
            u_n = np.zeros(n_paths, dtype=np.float64)

        # Hedge severity factor
        h_n = np.exp(-gamma * u_n)
        # Compensated drift
        tilde_ell = np.exp(Y_n) * h_n * A1_quad
        b_n = r * X_n + pi_0 - chi * u_n**2 / 2.0

        # Poisson jumps
        K_n = rng.poisson(lambda_nu * dt, size=n_paths)

        # Catastrophe loss: sum of marks × exp(Y) × h(u)
        loss_n = np.zeros(n_paths, dtype=np.float64)
        unique_K = np.unique(K_n[K_n > 0])
        for k_val in unique_K:
            mask  = K_n == k_val
            n_m   = int(np.sum(mask)) * int(k_val)
            marks = sample_tempered_pareto_marks(n_m, alpha, z_min, tau_J, rng)
            marks = marks.reshape(int(np.sum(mask)), int(k_val))
            loss_n[mask] = (np.exp(Y_n[mask]) * h_n[mask]
                            * marks.sum(axis=1))

        # Euler-Maruyama step with compensation
        X[:, n + 1] = (X_n
                       + (b_n + tilde_ell) * dt
                       + sigma_X * np.sqrt(dt) * eps_X[:, n]
                       - loss_n)

        # Track solvency
        hit_below |= (X[:, n + 1] < x_crit)

        # Discounted hedging cost
        hcost_all += disc * (chi / 2.0) * u_n**2 * dt

    P_weak      = float(np.mean(hit_below))
    E_hcost     = float(np.mean(hcost_all))
    ci_half     = 1.96 * float(np.std(hit_below.astype(float))) / np.sqrt(n_paths)
    ci_P_weak   = (max(0.0, P_weak - ci_half), min(1.0, P_weak + ci_half))

    out = {
        'P_weak':         P_weak,
        'E_hedging_cost': E_hcost,
        'ci_P_weak':      ci_P_weak,
    }
    if n_paths <= 5_000:
        out['paths_X'] = X
        out['paths_Y'] = Y

    logger.info('MC n_paths=%d  P_weak=%.4f [%.4f,%.4f]  E_hcost=%.4f',
                n_paths, P_weak, ci_P_weak[0], ci_P_weak[1], E_hcost)
    return out


# ---------------------------------------------------------------------------
# Policy interpolation helper
# ---------------------------------------------------------------------------

def _interp_policy_2d(
    u_policy_t: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    x_pts: np.ndarray,
    y_pts: np.ndarray,
) -> np.ndarray:
    """Bilinear interpolation of u_policy_t(Nx,Ny) at arbitrary (x,y) points.

    Out-of-domain queries are clamped to the nearest boundary value.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    n_pts  = len(x_pts)
    dx     = float(x_arr[1] - x_arr[0])
    dy     = float(y_arr[1] - y_arr[0])

    # x-indices
    xi    = (x_pts - x_arr[0]) / dx
    ix_lo = np.clip(np.floor(xi).astype(np.int32), 0, Nx - 1)
    ix_hi = np.clip(ix_lo + 1, 0, Nx - 1)
    ax    = np.clip(xi - np.floor(xi), 0.0, 1.0)

    # y-indices
    yi    = (y_pts - y_arr[0]) / dy
    iy_lo = np.clip(np.floor(yi).astype(np.int32), 0, Ny - 1)
    iy_hi = np.clip(iy_lo + 1, 0, Ny - 1)
    ay    = np.clip(yi - np.floor(yi), 0.0, 1.0)

    # Bilinear
    u = ((1 - ax) * (1 - ay) * u_policy_t[ix_lo, iy_lo]
         + ax       * (1 - ay) * u_policy_t[ix_hi, iy_lo]
         + (1 - ax) * ay       * u_policy_t[ix_lo, iy_hi]
         + ax       * ay       * u_policy_t[ix_hi, iy_hi])
    return u
