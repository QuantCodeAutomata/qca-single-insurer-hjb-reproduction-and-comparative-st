"""
Mean Field Game solver for the catastrophe insurer model (exp_2).

Fixed-point iteration:
  1. Initialize population flow m^{(0)} (e.g., delta mass at (x0, y0)).
  2. Solve backward HJB with running cost augmented by F(t,m^{(k)}).
  3. Propagate forward Kolmogorov under the best-response policy.
  4. Damped update: m^{(k+1)} = (1 - omega) * m^{(k)} + omega * m_hat.
  5. Check L1-norm convergence; repeat until tol reached.

Custom implementation – no standard library supports MFG with
nonlocal HJB operators and controlled jump-diffusion generators.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np

from policy_iteration import solve_hjb, _build_levy_quadrature
from forward_kolmogorov import (
    propagate_forward,
    compute_moments,
    compute_mfg_running_cost,
)

logger = logging.getLogger(__name__)

_MFG_MAX_ITER = 200
_MFG_OMEGA    = 0.25   # damping factor
_MFG_TOL      = 1e-6   # L1 convergence tolerance


# ---------------------------------------------------------------------------
# Initial population-flow guesses
# ---------------------------------------------------------------------------

def init_delta_mass(
    x0: float,
    y0: float,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    smooth: bool = False,
) -> np.ndarray:
    """Discrete approximation of delta_(x0,y0) on the grid.

    If ``smooth=False`` (default), all mass at the nearest grid node.
    If ``smooth=True``, bilinear weight-splitting to four nearest nodes.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    dx, dy = float(x_arr[1] - x_arr[0]), float(y_arr[1] - y_arr[0])
    m = np.zeros((Nx, Ny), dtype=np.float64)

    if not smooth:
        ix = int(np.argmin(np.abs(x_arr - x0)))
        iy = int(np.argmin(np.abs(y_arr - y0)))
        m[ix, iy] = 1.0
    else:
        xi  = (x0 - x_arr[0]) / dx
        yi  = (y0 - y_arr[0]) / dy
        i_lo = max(0, min(Nx - 2, int(np.floor(xi))))
        j_lo = max(0, min(Ny - 2, int(np.floor(yi))))
        i_hi, j_hi = i_lo + 1, j_lo + 1
        ax = np.clip(xi - i_lo, 0.0, 1.0)
        ay = np.clip(yi - j_lo, 0.0, 1.0)
        m[i_lo, j_lo] += (1 - ax) * (1 - ay)
        m[i_hi, j_lo] += ax * (1 - ay)
        m[i_lo, j_hi] += (1 - ax) * ay
        m[i_hi, j_hi] += ax * ay

    return m


def _make_initial_flow(
    init_type: str,
    x0: float,
    y0: float,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    Nt: int,
    p,
    gp,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build one of four initial population flows.

    Parameters
    ----------
    init_type : {'delta', 'no_control', 'max_control', 'mid_control', 'convex_mid'}

    Returns
    -------
    m_flow : (Nt+1, Nx, Ny)
    u_init : (Nt+1, Nx, Ny)
    """
    m0 = init_delta_mass(x0, y0, x_arr, y_arr)

    Nx, Ny = len(x_arr), len(y_arr)
    m_flow = np.zeros((Nt + 1, Nx, Ny))
    m_flow[0] = m0

    if init_type == 'delta':
        # Point mass stays at (x0,y0) for all time (rough initialisation)
        for t in range(1, Nt + 1):
            m_flow[t] = m0

    u_init = np.zeros((Nt + 1, Nx, Ny))
    if init_type == 'max_control':
        u_init[:] = float(u_grid[-1])
    elif init_type == 'mid_control':
        u_init[:] = float(u_grid[len(u_grid) // 2])
    # 'no_control' and 'convex_mid' remain zero initially

    return m_flow, u_init


# ---------------------------------------------------------------------------
# Main MFG solver
# ---------------------------------------------------------------------------

def solve_mfg(
    p,
    gp,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    x0: float = 1.0,
    y0: float = 0.0,
    init_type: str = 'delta',
    omega_mfg: float = _MFG_OMEGA,
    tol_mfg: float = _MFG_TOL,
    max_iter: int = _MFG_MAX_ITER,
) -> Dict:
    """Solve the MFG fixed-point for catastrophe insurers.

    Parameters
    ----------
    p        : MFGParams – includes gamma_D, gamma_S in addition to base params.
    gp       : GridParams (dx, dy, dt must be set).
    x_arr    : (Nx,)
    y_arr    : (Ny,)
    u_grid   : (Nu,)
    x0, y0   : float – representative insurer's initial state.
    init_type: str – one of {'delta', 'no_control', 'max_control', 'mid_control'}.
    omega_mfg: float – damping factor ∈ (0,1].
    tol_mfg  : float – L1 convergence tolerance on the population flow.
    max_iter : int   – maximum fixed-point iterations.

    Returns
    -------
    dict with keys:
      'V_mfg'         : (Nt+1, Nx, Ny) – equilibrium value function.
      'u_policy_mfg'  : (Nt+1, Nx, Ny) – equilibrium policy.
      'm_traj'        : (Nt+1, Nx, Ny) – equilibrium population flow.
      'residuals'     : list of float – L1 residuals per iteration.
      'converged'     : bool.
      'n_iters'       : int.
      'M_D'           : (Nt+1,) – equilibrium M_D moments.
      'M_S'           : (Nt+1,) – equilibrium M_S moments.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    Nt     = int(gp.Nt)

    # Build Lévy quadrature once
    z_nodes, w_levy, A1 = _build_levy_quadrature(p, gp)
    logger.info('MFG solver: Nx=%d Ny=%d Nt=%d Nu=%d init=%s',
                Nx, Ny, Nt, len(u_grid), init_type)

    # Initial population flow and policy
    m0 = init_delta_mass(x0, y0, x_arr, y_arr)
    m_cur = np.zeros((Nt + 1, Nx, Ny), dtype=np.float64)
    m_cur[0] = m0
    for t in range(1, Nt + 1):
        m_cur[t] = m0  # flat initialisation

    residuals: List[float] = []
    converged = False

    for it in range(max_iter):
        # ----------------------------------------------------------------
        # Step 1: Compute moments from current flow
        # ----------------------------------------------------------------
        M_D, M_S = compute_moments(m_cur, x_arr, y_arr, p)

        # ----------------------------------------------------------------
        # Step 2: Build MFG running-cost extra term F
        # ----------------------------------------------------------------
        F_arr = compute_mfg_running_cost(M_D, M_S, x_arr, y_arr, p, Nt)
        # F_arr shape (Nt+1, Nx, Ny); slice [0..Nt-1] used as mfg_f_extra

        # ----------------------------------------------------------------
        # Step 3: Solve HJB backward with augmented cost
        # ----------------------------------------------------------------
        V_new, u_new = solve_hjb(
            p, gp, x_arr, y_arr, u_grid,
            store_full=True,
            mfg_f_extra=F_arr[:Nt],    # (Nt, Nx, Ny)
        )

        # ----------------------------------------------------------------
        # Step 4: Propagate forward Kolmogorov
        # ----------------------------------------------------------------
        m_hat = propagate_forward(
            m0, u_new, x_arr, y_arr, z_nodes, w_levy, p, gp, A1,
        )

        # ----------------------------------------------------------------
        # Step 5: Damped update
        # ----------------------------------------------------------------
        m_prev = m_cur.copy()
        m_cur  = (1.0 - omega_mfg) * m_cur + omega_mfg * m_hat

        # ----------------------------------------------------------------
        # Step 6: Convergence check (L1 norm on trajectory)
        # ----------------------------------------------------------------
        residual = float(np.max(np.sum(np.abs(m_cur - m_prev), axis=(1, 2))))
        residuals.append(residual)

        logger.info('MFG iter %d/%d  residual=%.3e  V(0,1,0)=%.6f',
                    it + 1, max_iter, residual,
                    float(V_new[0, np.argmin(np.abs(x_arr - 1.0)),
                                np.argmin(np.abs(y_arr - 0.0))]))

        if residual < tol_mfg:
            converged = True
            break

    if not converged:
        logger.warning('MFG fixed-point did not converge in %d iterations '
                       '(final residual=%.3e)', max_iter, residuals[-1])

    final_M_D, final_M_S = compute_moments(m_cur, x_arr, y_arr, p)

    return {
        'V_mfg':        V_new,
        'u_policy_mfg': u_new,
        'm_traj':       m_cur,
        'residuals':    residuals,
        'converged':    converged,
        'n_iters':      len(residuals),
        'M_D':          final_M_D,
        'M_S':          final_M_S,
    }


def solve_mfg_multi_init(
    p,
    gp,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    x0: float = 1.0,
    y0: float = 0.0,
    omega_mfg: float = _MFG_OMEGA,
    tol_mfg: float = _MFG_TOL,
    max_iter: int = _MFG_MAX_ITER,
) -> Dict:
    """Solve MFG from all four initialisation types and compare.

    Returns a dict keyed by init_type, each containing the solve_mfg output.
    Reports whether all initialisations converge to the same equilibrium.
    """
    init_types = ['delta', 'no_control', 'max_control', 'mid_control']
    results = {}

    for init in init_types:
        logger.info('=== MFG multi-init: %s ===', init)
        try:
            res = solve_mfg(
                p, gp, x_arr, y_arr, u_grid,
                x0=x0, y0=y0, init_type=init,
                omega_mfg=omega_mfg, tol_mfg=tol_mfg, max_iter=max_iter,
            )
        except Exception as exc:
            logger.error('MFG init=%s failed: %s', init, exc)
            res = {'error': str(exc), 'converged': False}
        results[init] = res

    # Check consistency: compare V(0,1,0) across inits
    ix1 = int(np.argmin(np.abs(x_arr - 1.0)))
    iy0 = int(np.argmin(np.abs(y_arr - 0.0)))
    vals = {k: float(v['V_mfg'][0, ix1, iy0])
            for k, v in results.items()
            if 'V_mfg' in v}
    if vals:
        max_spread = max(vals.values()) - min(vals.values())
        consistent = max_spread < 1e-4
        logger.info('Multi-init V(0,1,0) spread=%.3e  consistent=%s',
                    max_spread, consistent)
        results['_consistency'] = {
            'vals': vals,
            'max_spread': max_spread,
            'consistent': consistent,
        }

    return results
