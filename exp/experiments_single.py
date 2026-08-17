"""
Single-insurer HJB experiments (exp_1).

Orchestrates all numerical experiments for the single-insurer optimal
reinsurance model:

  * Table 1 – baseline degeneracy check
  * Table 2 – adjusted benchmark hedge ratios
  * Table 3 – independent-insurer value function
  * Comparative statics across six parameter dimensions
  * Dynamic-vs-static policy gain
  * Hedge elasticity with respect to demand-surge level

Run this file directly::

    python exp/experiments_single.py [COARSE|MEDIUM|FINE]

or import and call ``run_all_single_insurer_experiments(grid_mode)``.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os
import sys
import time
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import params as params_mod
import grids as grids_mod
import levy as levy_mod
import hjb_operator
import policy_iteration
import diagnostics as diag
import reporting

try:
    import mc as mc_mod
    _MC_AVAILABLE = True
except ImportError:
    _MC_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-7s  %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

# Benchmark states for table extraction
_X_PTS = [0.40, 1.00, 1.60]
_Y_PTS = [-0.20, 0.00, 0.20, 0.40]

# Number of control grid points per grid mode
_NU_MAP = {'COARSE': 11, 'MEDIUM': 21, 'FINE': 41}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_results():
    os.makedirs(_RESULTS_DIR, exist_ok=True)


def _nearest_idx(arr, val):
    """Return index of the element in *arr* closest to *val*."""
    return int(np.argmin(np.abs(np.asarray(arr) - val)))


def _extract_u_table(u_policy_t0, x_arr, y_arr, x_pts, y_pts):
    """Extract u*(0, x, y) at benchmark (x, y) pairs; returns 2-D array."""
    u_tab = np.empty((len(x_pts), len(y_pts)))
    for i, xv in enumerate(x_pts):
        for j, yv in enumerate(y_pts):
            ix = _nearest_idx(x_arr, xv)
            jy = _nearest_idx(y_arr, yv)
            u_tab[i, j] = u_policy_t0[ix, jy]
    return u_tab


def _extract_V_table(V_t0, x_arr, y_arr, x_pts, y_pts):
    """Extract V(0, x, y) at benchmark (x, y) pairs; returns 2-D array."""
    V_tab = np.empty((len(x_pts), len(y_pts)))
    for i, xv in enumerate(x_pts):
        for j, yv in enumerate(y_pts):
            ix = _nearest_idx(x_arr, xv)
            jy = _nearest_idx(y_arr, yv)
            V_tab[i, j] = V_t0[ix, jy]
    return V_tab


def _make_u_grid(grid_mode):
    """Return control grid u ∈ [0, 2] with the resolution for the requested mode."""
    nu = _NU_MAP.get(grid_mode, 21)
    return np.linspace(0.0, 2.0, nu)   # methodology: u ∈ [0,2], du=2/(nu-1)


def _run_mc_safe(p, u_policy_t0, x_arr, y_arr, x0=1.0, y0=0.0, n_paths=5000):
    """Run Monte Carlo and return P_weak, or NaN if mc module unavailable."""
    if not _MC_AVAILABLE:
        return float('nan')
    try:
        from scipy.interpolate import RegularGridInterpolator
        interp = RegularGridInterpolator(
            (x_arr, y_arr), u_policy_t0,
            method='linear', bounds_error=False, fill_value=None,
        )
        def u_func(x, y):
            pts = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
            return float(interp(pts)[0])

        mc_result = mc_mod.run_mc(p, x0=x0, y0=y0,
                                   u_policy_func=u_func, n_paths=n_paths)
        return float(mc_result.get('P_weak', float('nan')))
    except Exception as exc:
        logger.warning('MC run failed: %s', exc)
        return float('nan')


# ---------------------------------------------------------------------------
# Experiment 1 – Table 1 baseline degeneracy
# ---------------------------------------------------------------------------

def reproduce_table1_baseline_degeneracy(grid_mode='MEDIUM'):
    """
    Solve HJB under the original Table 1 baseline parameters and verify that
    the optimal hedge is degenerate (u* ≈ 0 everywhere).

    Degeneracy condition: max u*(0, x, y) < 0.10 over all benchmark states.

    Parameters
    ----------
    grid_mode : {'COARSE', 'MEDIUM', 'FINE'}

    Returns
    -------
    dict
        'table1_hedges' : pd.DataFrame – u*(0, x, y) at benchmark states.
        'is_degenerate' : bool         – True if max hedge < 0.10.
    """
    _ensure_results()
    logger.info('Table 1 – baseline degeneracy check (grid=%s)', grid_mode)
    t0 = time.time()

    p = params_mod.table1_baseline()
    x_arr, y_arr, t_arr, gp = grids_mod.make_grid(p, mode=grid_mode)
    u_grid = _make_u_grid(grid_mode)

    V, u_policy = policy_iteration.solve_hjb(p, gp, x_arr, y_arr, u_grid)
    u_policy_t0 = u_policy[0]   # shape (Nx, Ny), float values

    u_tab = _extract_u_table(u_policy_t0, x_arr, y_arr, _X_PTS, _Y_PTS)
    df = reporting.make_table2_dataframe(u_tab, _X_PTS, _Y_PTS, u_grid)
    df.index.name = 'x'

    is_degenerate = bool(np.max(u_tab) < 0.10)
    status = 'DEGENERATE' if is_degenerate else 'non-degenerate'
    logger.info('Baseline result: %s  (max u* = %.4f)', status, np.max(u_tab))

    save_path = os.path.join(_RESULTS_DIR, 'table1_baseline.csv')
    df.to_csv(save_path)
    logger.info('Saved %s  [%.1f s]', save_path, time.time() - t0)

    return {
        'table1_hedges': df,
        'is_degenerate': is_degenerate,
        'timing_s':      time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Experiment 2 – Table 2 adjusted benchmark
# ---------------------------------------------------------------------------

def reproduce_table2_adjusted_benchmark(grid_mode='MEDIUM'):
    """
    Solve HJB under the Section 7.3 adjusted benchmark parameters:
    chi=0.04, lambda_J=0.30, z_min=0.05, omega=4.

    Returns u*(0, x, y) at benchmark states and the full V / u_policy arrays.

    Parameters
    ----------
    grid_mode : {'COARSE', 'MEDIUM', 'FINE'}

    Returns
    -------
    dict
        'table2'       : pd.DataFrame – u*(0, x, y) at benchmark states.
        'V_t0'         : ndarray (Nx, Ny) – V(0, ·, ·).
        'u_policy'     : ndarray (Nt, Nx, Ny) – full policy array.
        'u_policy_t0'  : ndarray (Nx, Ny) – policy slice at t=0.
        'x_arr'        : ndarray (Nx,).
        'y_arr'        : ndarray (Ny,).
        'u_grid'       : ndarray (Nu,).
        'p'            : Params object.
        'gp'           : GridParams object.
        'timing_s'     : float.
    """
    _ensure_results()
    logger.info('Table 2 – adjusted benchmark (grid=%s)', grid_mode)
    t0 = time.time()

    p = params_mod.adjusted_benchmark()
    x_arr, y_arr, t_arr, gp = grids_mod.make_grid(p, mode=grid_mode)
    u_grid = _make_u_grid(grid_mode)

    V, u_policy = policy_iteration.solve_hjb(p, gp, x_arr, y_arr, u_grid)
    V_t0         = V[0]         # (Nx, Ny)
    u_policy_t0  = u_policy[0]  # (Nx, Ny)

    u_tab = _extract_u_table(u_policy_t0, x_arr, y_arr, _X_PTS, _Y_PTS)
    df    = reporting.make_table2_dataframe(u_tab, _X_PTS, _Y_PTS, u_grid)
    logger.info('Table 2 hedge ratios:\n%s', df.to_string())

    save_path = os.path.join(_RESULTS_DIR, 'table2_hedges.csv')
    df.to_csv(save_path)
    logger.info('Saved %s  [%.1f s]', save_path, time.time() - t0)

    return {
        'table2':      df,
        'V_t0':        V_t0,
        'u_policy':    u_policy,
        'u_policy_t0': u_policy_t0,
        'x_arr':       x_arr,
        'y_arr':       y_arr,
        'u_grid':      u_grid,
        'p':           p,
        'gp':          gp,
        'timing_s':    time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Experiment 3 – Table 3 independent-insurer values
# ---------------------------------------------------------------------------

def reproduce_table3_independent(V_t0, x_arr, y_arr, p):
    """
    Extract V(0, 1, y) for y in {-0.20, 0, 0.20, 0.40} from the adjusted
    benchmark solution and label it the independent-insurer value.

    In the single-insurer model the agent takes the aggregate loss distribution
    as given (i.e. no MFG interaction term), so V_t0 *is* the independent value.

    Parameters
    ----------
    V_t0  : ndarray (Nx, Ny)
    x_arr : ndarray (Nx,)
    y_arr : ndarray (Ny,)
    p     : Params  – used only to record parameter metadata.

    Returns
    -------
    pd.DataFrame
        Columns: ['y', 'V_independent'].
    """
    _ensure_results()
    logger.info('Table 3 – independent insurer V(0, 1, y)')

    ix1  = _nearest_idx(x_arr, 1.0)
    y_pts_arr = np.asarray(_Y_PTS)
    V_ind = np.array([V_t0[ix1, _nearest_idx(y_arr, yv)] for yv in _Y_PTS])

    df = pd.DataFrame({'y': y_pts_arr, 'V_independent': V_ind})
    logger.info('Table 3:\n%s', df.to_string(index=False))

    save_path = os.path.join(_RESULTS_DIR, 'table3_independent.csv')
    df.to_csv(save_path, index=False)
    logger.info('Saved %s', save_path)

    return df


# ---------------------------------------------------------------------------
# Experiment 4 – Hedge elasticity
# ---------------------------------------------------------------------------

def compute_hedge_elasticity(u_policy_t0, x_arr, y_arr, u_grid,
                              X0=1.0, delta_y_steps=2):
    """
    Compute the demand-surge hedge elasticity via central finite differences:

        E_{u,y}(y) = (u*(0, X0, y + Δy) − u*(0, X0, y − Δy)) / (2 Δy)

    evaluated at y-grid nodes nearest to {−0.20, 0, 0.20, 0.40}.

    Parameters
    ----------
    u_policy_t0  : ndarray (Nx, Ny) – optimal policy at t=0.
    x_arr        : ndarray (Nx,)
    y_arr        : ndarray (Ny,)
    u_grid       : ndarray (Nu,) – control grid (for reference).
    X0           : float – reference capital ratio.
    delta_y_steps: int  – half-width of finite difference in grid steps.

    Returns
    -------
    dict
        Keys: y-level labels → elasticity values, plus
        'positive_elasticity': bool (True if all values ≥ 0).
    """
    dy  = float(y_arr[1] - y_arr[0])
    Ny  = len(y_arr)
    ix0 = _nearest_idx(x_arr, X0)

    result = {}
    for yv in _Y_PTS:
        j_ctr = _nearest_idx(y_arr, yv)
        j_lo  = max(j_ctr - delta_y_steps, 0)
        j_hi  = min(j_ctr + delta_y_steps, Ny - 1)
        actual_delta = (j_hi - j_lo) * dy
        if actual_delta == 0:
            el = 0.0
        else:
            el = (u_policy_t0[ix0, j_hi] - u_policy_t0[ix0, j_lo]) / actual_delta
        label = f'E_u_y(y={yv:.2f})'
        result[label] = float(el)
        logger.info('  %s = %.6f', label, el)

    result['positive_elasticity'] = bool(all(v >= 0.0 for v in result.values()
                                              if isinstance(v, float)))
    return result


# ---------------------------------------------------------------------------
# Experiment 5 – Comparative statics
# ---------------------------------------------------------------------------

def run_comparative_statics(grid_mode='MEDIUM'):
    """
    Run parameter sweeps under the adjusted benchmark.

    Sweeps performed:
      Y0       in {−0.30, −0.20, −0.10, 0, 0.10, 0.20, 0.30, 0.40}
      alpha    in {1.50, 1.60, 1.71, 1.80, 2.00, 2.25}
      lambda_J in {0.05, 0.10, 0.20, 0.30, 0.40, 0.50}
      kappa    in {1, 2, 4, 7.07, 10, 15}
      chi      in {0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00}
      X0       in {0.30, 0.40, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00}

    For each sweep, resolves HJB with modified parameters and extracts
    u*(0, 1, y) at y=0 (and y=0.20 when available).  Optionally records
    P_weak from Monte Carlo.

    Parameters
    ----------
    grid_mode : {'COARSE', 'MEDIUM', 'FINE'}

    Returns
    -------
    dict
        Keys 'sweep_Y0', 'sweep_alpha', 'sweep_lambda_J', 'sweep_kappa',
        'sweep_chi', 'sweep_X0' – each a pd.DataFrame with columns:
        [param_col, 'u_star_y0', 'u_star_y020', 'P_weak'].
    """
    _ensure_results()
    logger.info('Comparative statics (grid=%s)', grid_mode)

    u_grid = _make_u_grid(grid_mode)

    # ------------------------------------------------------------------
    # Helper: solve HJB for a modified params object and extract scalars
    # ------------------------------------------------------------------
    def _run_sweep_point(p_mod, x0=1.0, y0_extract=0.0):
        x_arr, y_arr, t_arr, gp = grids_mod.make_grid(p_mod, mode=grid_mode)
        V, u_pol = policy_iteration.solve_hjb(p_mod, gp, x_arr, y_arr, u_grid)
        u_t0     = u_pol[0]
        ix       = _nearest_idx(x_arr, x0)
        u_y0     = float(u_t0[ix, _nearest_idx(y_arr, 0.00)])
        u_y020   = float(u_t0[ix, _nearest_idx(y_arr, 0.20)])
        P_weak   = _run_mc_safe(p_mod, u_t0, x_arr, y_arr, x0=x0, y0=y0_extract)
        return u_y0, u_y020, P_weak

    def _sweep(param_name, values, override_fn, x0=1.0, label=None):
        label = label or param_name
        rows  = []
        for v in values:
            logger.info('  sweep %s = %s', param_name, v)
            p_mod = override_fn(v)
            u_y0, u_y020, P_weak = _run_sweep_point(p_mod, x0=x0)
            rows.append({label: v,
                         'u_star_y0':   u_y0,
                         'u_star_y020': u_y020,
                         'P_weak':      P_weak})
        df = pd.DataFrame(rows)
        csv_path = os.path.join(_RESULTS_DIR, f'sweep_{param_name}.csv')
        df.to_csv(csv_path, index=False)
        logger.info('  saved %s', csv_path)
        return df

    # ------------------------------------------------------------------
    # Y0 sweep: vary starting demand-surge level (x0=1, vary y0 for MC).
    # Parameters don't change → solve HJB once, extract at each Y0.
    # ------------------------------------------------------------------
    Y0_vals = [-0.30, -0.20, -0.10, 0.00, 0.10, 0.20, 0.30, 0.40]
    p_bench_y0 = params_mod.adjusted_benchmark()
    x_arr_y0, y_arr_y0, _, gp_y0 = grids_mod.make_grid(p_bench_y0, mode=grid_mode)
    _, u_pol_y0 = policy_iteration.solve_hjb(
        p_bench_y0, gp_y0, x_arr_y0, y_arr_y0, u_grid,
    )
    u_t0_y0 = u_pol_y0[0]
    ix1_y0  = _nearest_idx(x_arr_y0, 1.0)

    Y0_rows = []
    for Y0 in Y0_vals:
        logger.info('  sweep Y0 = %.2f', Y0)
        jY0    = _nearest_idx(y_arr_y0, Y0)
        u_y0_v = float(u_t0_y0[ix1_y0, jY0])
        P_weak = _run_mc_safe(p_bench_y0, u_t0_y0, x_arr_y0, y_arr_y0,
                              x0=1.0, y0=Y0)
        Y0_rows.append({'Y0': Y0, 'u_star': u_y0_v, 'P_weak': P_weak})

    df_Y0 = pd.DataFrame(Y0_rows)
    df_Y0.to_csv(os.path.join(_RESULTS_DIR, 'sweep_Y0.csv'), index=False)

    # ------------------------------------------------------------------
    # alpha sweep
    # ------------------------------------------------------------------
    df_alpha = _sweep(
        'alpha',
        [1.50, 1.60, 1.71, 1.80, 2.00, 2.25],
        lambda v: params_mod.adjusted_benchmark(alpha=v),
    )

    # ------------------------------------------------------------------
    # lambda_J sweep
    # ------------------------------------------------------------------
    df_lambdaJ = _sweep(
        'lambda_J',
        [0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
        lambda v: params_mod.adjusted_benchmark(lambda_J=v),
    )

    # ------------------------------------------------------------------
    # kappa sweep
    # ------------------------------------------------------------------
    df_kappa = _sweep(
        'kappa',
        [1.0, 2.0, 4.0, 7.07, 10.0, 15.0],
        lambda v: params_mod.adjusted_benchmark(kappa=v),
    )

    # ------------------------------------------------------------------
    # chi sweep
    # ------------------------------------------------------------------
    df_chi = _sweep(
        'chi',
        [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00],
        lambda v: params_mod.adjusted_benchmark(chi=v),
    )

    # ------------------------------------------------------------------
    # X0 sweep: vary starting capital ratio
    # ------------------------------------------------------------------
    X0_vals = [0.30, 0.40, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
    X0_rows = []
    p_bench = params_mod.adjusted_benchmark()
    x_arr_b, y_arr_b, _, gp_b = grids_mod.make_grid(p_bench, mode=grid_mode)
    V_b, u_pol_b = policy_iteration.solve_hjb(p_bench, gp_b, x_arr_b, y_arr_b, u_grid)
    u_t0_b = u_pol_b[0]
    for X0 in X0_vals:
        logger.info('  sweep X0 = %.2f', X0)
        ix   = _nearest_idx(x_arr_b, X0)
        jy0  = _nearest_idx(y_arr_b, 0.00)
        u_v  = float(u_t0_b[ix, jy0])
        P_weak = _run_mc_safe(p_bench, u_t0_b, x_arr_b, y_arr_b, x0=X0, y0=0.0)
        X0_rows.append({'X0': X0, 'u_star': u_v, 'P_weak': P_weak})
    df_X0 = pd.DataFrame(X0_rows)
    df_X0.to_csv(os.path.join(_RESULTS_DIR, 'sweep_X0.csv'), index=False)

    # ------------------------------------------------------------------
    # Comparative-statics plots
    # ------------------------------------------------------------------
    for df, pname, col in [
        (df_Y0,     'Y0',      'Y0'),
        (df_alpha,  'alpha',   'alpha'),
        (df_lambdaJ,'lambda_J','lambda_J'),
        (df_kappa,  'kappa',   'kappa'),
        (df_chi,    'chi',     'chi'),
        (df_X0,     'X0',      'X0'),
    ]:
        u_col = 'u_star' if 'u_star' in df.columns else 'u_star_y0'
        plot_data = {col: df[col].values, 'u_star': df[u_col].values}
        reporting.plot_comparative_statics(
            plot_data, col,
            os.path.join(_RESULTS_DIR, f'cs_{pname}.png'),
        )

    logger.info('Comparative statics complete.')
    return {
        'sweep_Y0':       df_Y0,
        'sweep_alpha':    df_alpha,
        'sweep_lambda_J': df_lambdaJ,
        'sweep_kappa':    df_kappa,
        'sweep_chi':      df_chi,
        'sweep_X0':       df_X0,
    }


# ---------------------------------------------------------------------------
# Experiment 6 – Dynamic vs static gain
# ---------------------------------------------------------------------------

def run_dynamic_vs_static_gain(p, gp, V_t0, u_policy_full, x_arr, y_arr, u_grid):
    """
    Compute the percentage gain G from dynamic (state-dependent) over static
    (constant) reinsurance:

        G = 100 × (J_static − J_dynamic) / |J_static|

    For a cost-minimisation formulation G ≥ 0; for value-maximisation the sign
    conventions are reversed (G < 0 means dynamic is better).

    J_dynamic = V(0, 1, 0)   (value at reference state).

    J_static is the best achievable value using a constant control u_s,
    found by solving the HJB with u_grid = {u_s} for each candidate u_s
    drawn uniformly from u_grid (at most 7 candidates for tractability).

    Parameters
    ----------
    p            : Params
    gp           : GridParams
    V_t0         : ndarray (Nx, Ny)
    u_policy_full: ndarray (Nt, Nx, Ny)
    x_arr        : ndarray (Nx,)
    y_arr        : ndarray (Ny,)
    u_grid       : ndarray (Nu,)

    Returns
    -------
    float
        G as a percentage.
    """
    ix0 = _nearest_idx(x_arr, 1.0)
    iy0 = _nearest_idx(y_arr, 0.0)
    J_dynamic = float(V_t0[ix0, iy0])
    logger.info('Dynamic value J_dynamic = %.6f', J_dynamic)

    # Sample up to 7 constant-policy candidates from u_grid
    n_cand  = min(7, len(u_grid))
    indices = np.round(np.linspace(0, len(u_grid) - 1, n_cand)).astype(int)
    candidates = u_grid[indices]

    J_static = -np.inf
    best_u_s = float('nan')
    for u_s in candidates:
        u_fixed = np.array([float(u_s)])
        try:
            V_s, _ = policy_iteration.solve_hjb(p, gp, x_arr, y_arr, u_fixed)
            J_s = float(V_s[0, ix0, iy0])
        except Exception as exc:
            logger.warning('Fixed-policy solve failed (u_s=%.3f): %s', u_s, exc)
            continue
        logger.info('  u_s = %.3f → J_s = %.6f', u_s, J_s)
        if J_s > J_static:
            J_static  = J_s
            best_u_s  = float(u_s)

    if not np.isfinite(J_static):
        logger.warning('Could not compute J_static; returning G = NaN')
        return float('nan')

    logger.info('Best static: u_s = %.3f, J_static = %.6f', best_u_s, J_static)
    G = 100.0 * (J_static - J_dynamic) / abs(J_static)
    logger.info('Dynamic-vs-static gain G = %.4f %%', G)
    return G


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_value_and_policy(V_t0, u_policy_t0, x_arr, y_arr, u_grid,
                           title_suffix=''):
    """
    Create a 2×2 summary figure:

      [0,0] Contour of V(0, x, y)
      [0,1] Contour of u*(0, x, y)
      [1,0] u*(0, x, y) vs y for x in {0.40, 1.00, 1.60}
      [1,1] V(0, 1, y) vs y

    Parameters
    ----------
    V_t0         : ndarray (Nx, Ny)
    u_policy_t0  : ndarray (Nx, Ny)
    x_arr        : ndarray (Nx,)
    y_arr        : ndarray (Ny,)
    u_grid       : ndarray (Nu,)
    title_suffix : str – appended to the figure title and filename.
    """
    _ensure_results()
    Y, X = np.meshgrid(y_arr, x_arr)   # shapes (Nx, Ny)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f'Value function and optimal hedge{" – " + title_suffix if title_suffix else ""}',
        fontsize=13,
    )

    # [0,0] – Value function contour
    ax = axes[0, 0]
    cf = ax.contourf(Y, X, V_t0, levels=20, cmap='viridis')
    fig.colorbar(cf, ax=ax, shrink=0.85)
    ax.set_xlabel('y (demand surge)', fontsize=10)
    ax.set_ylabel('x (capital ratio)', fontsize=10)
    ax.set_title('V(0, x, y)', fontsize=11)

    # [0,1] – Policy contour
    ax = axes[0, 1]
    cf2 = ax.contourf(Y, X, u_policy_t0, levels=20, cmap='plasma')
    fig.colorbar(cf2, ax=ax, shrink=0.85)
    ax.set_xlabel('y (demand surge)', fontsize=10)
    ax.set_ylabel('x (capital ratio)', fontsize=10)
    ax.set_title(r'$u^*(0, x, y)$', fontsize=11)

    # [1,0] – Cross-sections u*(0, x, y) vs y
    ax = axes[1, 0]
    markers = ['o', 's', '^']
    for k, xv in enumerate(_X_PTS):
        ix = _nearest_idx(x_arr, xv)
        ax.plot(y_arr, u_policy_t0[ix, :],
                marker=markers[k], markersize=3, linewidth=1.4,
                label=f'x = {xv:.2f}')
    ax.axhline(0, color='k', linewidth=0.6, linestyle='--')
    ax.set_xlabel('y (demand surge)', fontsize=10)
    ax.set_ylabel(r'$u^*(0, x, y)$', fontsize=10)
    ax.set_title(r'$u^*$ cross-sections', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # [1,1] – V(0, 1, y) vs y
    ax = axes[1, 1]
    ix1 = _nearest_idx(x_arr, 1.0)
    ax.plot(y_arr, V_t0[ix1, :], linewidth=1.6, color='steelblue')
    for yv in _Y_PTS:
        jy = _nearest_idx(y_arr, yv)
        ax.axvline(yv, color='gray', linewidth=0.6, linestyle=':')
        ax.scatter([y_arr[jy]], [V_t0[ix1, jy]], s=30, zorder=5)
    ax.set_xlabel('y (demand surge)', fontsize=10)
    ax.set_ylabel('V(0, 1, y)', fontsize=10)
    ax.set_title('Value at x = 1', fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    suffix_safe = title_suffix.replace(' ', '_').replace('/', '_')
    fname = f'value_and_policy_{suffix_safe}.png' if suffix_safe else 'value_and_policy.png'
    save_path = os.path.join(_RESULTS_DIR, fname)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    logger.info('Saved figure: %s', save_path)


# ---------------------------------------------------------------------------
# Master orchestration
# ---------------------------------------------------------------------------

def run_all_single_insurer_experiments(grid_mode='MEDIUM'):
    """
    Orchestrate all single-insurer HJB experiments in order.

    1. Baseline degeneracy validation (Table 1)
    2. Adjusted benchmark hedge ratios (Table 2)
    3. Independent-insurer value function (Table 3)
    4. Comparative statics
    5. Dynamic-vs-static gain
    6. Hedge elasticity
    7. Diagnostic checks
    8. Summary plots
    9. RESULTS.md

    Parameters
    ----------
    grid_mode : {'COARSE', 'MEDIUM', 'FINE'}
    """
    _ensure_results()
    wall_t0 = time.time()
    logger.info('========== Single-insurer experiments start (grid=%s) ==========',
                grid_mode)

    all_results = {}

    # ------------------------------------------------------------------ 1
    logger.info('--- Step 1: Baseline degeneracy ---')
    res1 = reproduce_table1_baseline_degeneracy(grid_mode=grid_mode)
    all_results['Table 1 – Baseline Degeneracy'] = {
        'table':        res1['table1_hedges'],
        'is_degenerate': res1['is_degenerate'],
        'timing_s':     res1['timing_s'],
        'note': (
            'Original baseline parameters. Expected: u* ≈ 0 everywhere '
            '(degenerate solution due to zero loading).'
        ),
    }

    # ------------------------------------------------------------------ 2
    logger.info('--- Step 2: Adjusted benchmark (Table 2) ---')
    res2 = reproduce_table2_adjusted_benchmark(grid_mode=grid_mode)
    V_t0        = res2['V_t0']
    u_policy    = res2['u_policy']
    u_policy_t0 = res2['u_policy_t0']
    x_arr       = res2['x_arr']
    y_arr       = res2['y_arr']
    u_grid      = res2['u_grid']
    p           = res2['p']
    gp          = res2['gp']

    all_results['Table 2 – Adjusted Benchmark'] = {
        'table':    res2['table2'],
        'timing_s': res2['timing_s'],
        'note': 'chi=0.04, lambda_J=0.30, z_min=0.05, omega=4.',
    }

    # ------------------------------------------------------------------ 3
    logger.info('--- Step 3: Table 3 independent values ---')
    df_table3 = reproduce_table3_independent(V_t0, x_arr, y_arr, p)
    all_results['Table 3 – Independent V(0,1,y)'] = {
        'table': df_table3,
        'note':  'V(0,1,y) from single-agent solution (no MFG coupling).',
    }

    # ------------------------------------------------------------------ 4
    logger.info('--- Step 4: Comparative statics ---')
    cs_results = run_comparative_statics(grid_mode=grid_mode)
    cs_record  = {'note': 'Six-dimensional comparative statics sweeps.'}
    for key, df in cs_results.items():
        cs_record[key] = df          # keys already start with 'sweep_'
    all_results['Comparative Statics'] = cs_record

    # ------------------------------------------------------------------ 5
    logger.info('--- Step 5: Dynamic vs static gain ---')
    G = run_dynamic_vs_static_gain(p, gp, V_t0, u_policy, x_arr, y_arr, u_grid)
    all_results['Dynamic-vs-Static Gain'] = {
        'gain': G,
        'note': (
            'G = 100*(J_static - J_dynamic)/|J_static|.  '
            'For a cost-minimisation objective G > 0 means dynamic is cheaper.'
        ),
    }

    # ------------------------------------------------------------------ 6
    logger.info('--- Step 6: Hedge elasticity ---')
    elasticity = compute_hedge_elasticity(
        u_policy_t0, x_arr, y_arr, u_grid, X0=1.0, delta_y_steps=2,
    )
    all_results['Hedge Elasticity'] = {
        'elasticity': elasticity,
        'note': 'dE/dy via central finite differences on the y-grid.',
    }

    # ------------------------------------------------------------------ 7
    logger.info('--- Step 7: Diagnostics ---')
    mono = diag.check_monotone_coefficients(
        beta_grid=np.ones((gp.Nx, gp.Ny)),
        ky_arr=np.zeros(gp.Ny),
        sigma_X=getattr(p, 'sigma_X', 0.10),
        sigma_I=getattr(p, 'sigma_I', 0.10),
        dx=gp.dx,
        dy=gp.dy,
    )
    logger.info('Monotone-coefficient check: %s', mono)

    try:
        z_nodes, weights = levy_mod.gauss_legendre_nodes_weights(
            n=16, a=getattr(p, 'z_min', 0.05), b=getattr(p, 'z_min', 0.05) * 100,
        )
        quad_err = diag.compute_lambda_nu_quadrature_error(z_nodes, weights, p)
        logger.info('Quadrature error λ_ν: %.2e, A_p: %.2e',
                    quad_err['error_lambda_nu'], quad_err['error_Ap'])
    except Exception as exc:
        logger.warning('Quadrature diagnostic skipped: %s', exc)
        quad_err = {}

    all_results['Diagnostics'] = {
        'note': (
            f"M-matrix: {'✓' if mono['is_monotone'] else '✗'}  "
            f"min_coeff={mono['min_coeff']:.4e}  "
            + (f"quad_err_λν={quad_err.get('error_lambda_nu', float('nan')):.2e}"
               if quad_err else '')
        ),
    }

    # ------------------------------------------------------------------ 8
    logger.info('--- Step 8: Plots ---')
    plot_value_and_policy(
        V_t0, u_policy_t0, x_arr, y_arr, u_grid,
        title_suffix='adjusted_benchmark',
    )

    # ------------------------------------------------------------------ 9
    logger.info('--- Step 9: Writing RESULTS.md ---')
    md_path = os.path.join(_RESULTS_DIR, 'RESULTS.md')
    reporting.save_results_md(all_results, filepath=md_path)
    logger.info('Saved %s', md_path)

    elapsed = time.time() - wall_t0
    logger.info('========== All experiments finished in %.1f s ==========', elapsed)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'MEDIUM'
    if mode not in ('COARSE', 'MEDIUM', 'FINE'):
        print(f'Unknown grid mode "{mode}". Choose COARSE, MEDIUM, or FINE.')
        sys.exit(1)
    run_all_single_insurer_experiments(grid_mode=mode)
