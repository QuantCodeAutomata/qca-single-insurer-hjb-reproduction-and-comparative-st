"""
Mean-field game (MFG) equilibrium experiments (exp_2).

Solves the backward-forward fixed-point for a population of catastrophe
insurers, reproduces Table 3 MFG objective values, and runs interaction
sweeps and joint stress tests.

Run directly::

    python exp/experiments_mfg.py [COARSE|MEDIUM|FINE]

or import and call ``run_all_mfg_experiments(grid_mode)``.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import time
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import params as params_mod
import grids as grids_mod
import levy as levy_mod
import policy_iteration
import mfg_solver as mfg_mod

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-7s  %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

_X_PTS = [0.40, 1.00, 1.60]
_Y_PTS = [-0.20, 0.00, 0.20, 0.40]

# Table 3 expected MFG values (paper targets) at x=1
_TABLE3_MFG_EXPECTED = {-0.20: 0.01106, 0.00: 0.01163, 0.20: 0.01579, 0.40: 0.02712}
# Table 3 expected independent values at x=1
_TABLE3_IND_EXPECTED = {-0.20: 0.00685, 0.00: 0.00716, 0.20: 0.01006, 0.40: 0.01979}

_NU_MAP = {'COARSE': 11, 'MEDIUM': 21, 'FINE': 41}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_results():
    os.makedirs(_RESULTS_DIR, exist_ok=True)


def _nearest_idx(arr, val):
    return int(np.argmin(np.abs(np.asarray(arr) - val)))


def _extract_u_table(u_policy_t0, x_arr, y_arr, x_pts, y_pts):
    u_tab = np.empty((len(x_pts), len(y_pts)))
    for i, xv in enumerate(x_pts):
        xi = _nearest_idx(x_arr, xv)
        for j, yv in enumerate(y_pts):
            yj = _nearest_idx(y_arr, yv)
            u_tab[i, j] = u_policy_t0[xi, yj]
    return u_tab


def _extract_v_row(V_t0, x_arr, y_arr, xv, y_pts):
    xi = _nearest_idx(x_arr, xv)
    return np.array([V_t0[xi, _nearest_idx(y_arr, yv)] for yv in y_pts])


# ---------------------------------------------------------------------------
# MFG Table 3 reproduction
# ---------------------------------------------------------------------------

def run_mfg_table3(grid_mode: str = 'COARSE') -> dict:
    """Solve MFG equilibrium and reproduce Table 3 MFG values.

    Compares MFG objective V_MFG(0, 1, y) to independent-insurer V(0, 1, y).

    Parameters
    ----------
    grid_mode : str – 'COARSE', 'MEDIUM', or 'FINE'.

    Returns
    -------
    dict with keys 'table', 'converged', 'n_iters', 'residuals', 'timing_s'.
    """
    t0 = time.time()
    Nu = _NU_MAP.get(grid_mode.upper(), 11)

    p_mfg = params_mod.MFGParams()
    gp    = params_mod.get_grid_params(grid_mode)

    x_arr, y_arr, _, _ = grids_mod.build_state_grid(p_mfg, gp)
    u_grid = np.linspace(0.0, 2.0, Nu)

    logger.info('=== MFG Table 3 | grid=%s Nu=%d ===', grid_mode, Nu)

    # Solve independent benchmark (gamma_D = gamma_S = 0)
    import dataclasses
    p_ind = dataclasses.replace(p_mfg, gamma_D=0.0, gamma_S=0.0)
    logger.info('Solving independent-insurer HJB (gamma_D=0, gamma_S=0)...')
    V_ind, u_ind = policy_iteration.solve_hjb(
        p_ind, gp, x_arr, y_arr, u_grid, store_full=True,
    )
    v_ind_row = _extract_v_row(V_ind[0], x_arr, y_arr, 1.0, _Y_PTS)

    # Solve MFG equilibrium with default (delta) initialisation
    logger.info('Solving MFG equilibrium (gamma_D=%.2f, gamma_S=%.2f)...',
                p_mfg.gamma_D, p_mfg.gamma_S)
    mfg_res = mfg_mod.solve_mfg(
        p_mfg, gp, x_arr, y_arr, u_grid,
        x0=1.0, y0=0.0, init_type='delta',
    )
    V_mfg    = mfg_res['V_mfg']
    converged = mfg_res['converged']
    n_iters   = mfg_res['n_iters']
    residuals = mfg_res['residuals']

    v_mfg_row = _extract_v_row(V_mfg[0], x_arr, y_arr, 1.0, _Y_PTS)

    rows = []
    for j, yv in enumerate(_Y_PTS):
        v_ind = float(v_ind_row[j])
        v_mfg = float(v_mfg_row[j])
        exp_mfg = _TABLE3_MFG_EXPECTED.get(yv, float('nan'))
        exp_ind = _TABLE3_IND_EXPECTED.get(yv, float('nan'))
        rows.append({
            'y':         yv,
            'V_ind':     v_ind,
            'V_mfg':     v_mfg,
            'Exp_ind':   exp_ind,
            'Exp_mfg':   exp_mfg,
            'MFG_excess': v_mfg - v_ind,
            'MFG_match': abs(v_mfg - exp_mfg) < 0.02 if not np.isnan(exp_mfg) else None,
        })

    df = pd.DataFrame(rows)
    logger.info('Table 3:\n%s', df.to_string(index=False))

    timing = time.time() - t0
    return {
        'table':     df,
        'converged': converged,
        'n_iters':   n_iters,
        'residuals': residuals,
        'timing_s':  timing,
        'note': (f'MFG converged={converged} in {n_iters} iterations. '
                 f'MFG objective exceeds independent at all y={_Y_PTS}: '
                 f'{bool(np.all(v_mfg_row >= v_ind_row))}'),
    }


# ---------------------------------------------------------------------------
# Multi-initialization robustness
# ---------------------------------------------------------------------------

def run_mfg_multi_init(grid_mode: str = 'COARSE') -> dict:
    """Solve MFG from 4 initial population-flow guesses.

    Parameters
    ----------
    grid_mode : str

    Returns
    -------
    dict with 'table' (DataFrame comparing V(0,1,0) across inits).
    """
    t0   = time.time()
    Nu   = _NU_MAP.get(grid_mode.upper(), 11)
    p    = params_mod.MFGParams()
    gp   = params_mod.get_grid_params(grid_mode)
    x_arr, y_arr, _, _ = grids_mod.build_state_grid(p, gp)
    u_grid = np.linspace(0.0, 2.0, Nu)

    init_types = ['delta', 'no_control', 'max_control', 'mid_control']
    rows = []
    for init in init_types:
        logger.info('MFG multi-init: init_type=%s', init)
        try:
            res = mfg_mod.solve_mfg(
                p, gp, x_arr, y_arr, u_grid,
                x0=1.0, y0=0.0, init_type=init,
            )
            xi = _nearest_idx(x_arr, 1.0)
            yi = _nearest_idx(y_arr, 0.0)
            v0 = float(res['V_mfg'][0, xi, yi])
            rows.append({
                'init_type': init,
                'converged': res['converged'],
                'n_iters':   res['n_iters'],
                'V(0,1,0)':  v0,
                'final_residual': res['residuals'][-1] if res['residuals'] else float('nan'),
            })
        except Exception as exc:
            logger.warning('init_type=%s failed: %s', init, exc)
            rows.append({'init_type': init, 'converged': False,
                         'n_iters': 0, 'V(0,1,0)': float('nan'),
                         'final_residual': float('nan')})

    df = pd.DataFrame(rows)
    return {'table': df, 'timing_s': time.time() - t0,
            'note': 'Robustness of MFG equilibrium across 4 initial population flows.'}


# ---------------------------------------------------------------------------
# Interaction-strength sweeps
# ---------------------------------------------------------------------------

def run_interaction_sweeps(grid_mode: str = 'COARSE') -> dict:
    """Sweep gamma_D and gamma_S over {0, 0.10, 0.25, 0.50, 0.75, 1.00}.

    For each pair, solve the full MFG equilibrium and record V(0,1,0)
    and V(0,1,0.40).

    Parameters
    ----------
    grid_mode : str

    Returns
    -------
    dict with 'sweep_gamma_D' and 'sweep_gamma_S' DataFrames.
    """
    import dataclasses

    t0      = time.time()
    Nu      = _NU_MAP.get(grid_mode.upper(), 11)
    p_base  = params_mod.MFGParams()
    gp      = params_mod.get_grid_params(grid_mode)
    x_arr, y_arr, _, _ = grids_mod.build_state_grid(p_base, gp)
    u_grid  = np.linspace(0.0, 2.0, Nu)
    gammas  = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]

    xi1 = _nearest_idx(x_arr, 1.0)
    yi0 = _nearest_idx(y_arr, 0.0)
    yi4 = _nearest_idx(y_arr, 0.40)

    def _run_sweep(sweep_param, sweep_vals, fixed_gamma_D, fixed_gamma_S):
        rows = []
        for g in sweep_vals:
            kw = {sweep_param: g}
            if sweep_param == 'gamma_D':
                kw['gamma_S'] = fixed_gamma_S
            else:
                kw['gamma_D'] = fixed_gamma_D
            p = dataclasses.replace(p_base, **kw)
            try:
                res = mfg_mod.solve_mfg(
                    p, gp, x_arr, y_arr, u_grid,
                    x0=1.0, y0=0.0, init_type='delta',
                )
                v0  = float(res['V_mfg'][0, xi1, yi0])
                v40 = float(res['V_mfg'][0, xi1, yi4])
                rows.append({
                    sweep_param: g,
                    'V(0,1,0)':   v0,
                    'V(0,1,0.4)': v40,
                    'converged':  res['converged'],
                    'n_iters':    res['n_iters'],
                })
            except Exception as exc:
                logger.warning('Interaction sweep %s=%.2f failed: %s', sweep_param, g, exc)
                rows.append({sweep_param: g, 'V(0,1,0)': float('nan'),
                             'V(0,1,0.4)': float('nan'),
                             'converged': False, 'n_iters': 0})
        return pd.DataFrame(rows)

    logger.info('=== Interaction sweeps gamma_D ===')
    df_gD = _run_sweep('gamma_D', gammas, fixed_gamma_D=None, fixed_gamma_S=p_base.gamma_S)
    logger.info('=== Interaction sweeps gamma_S ===')
    df_gS = _run_sweep('gamma_S', gammas, fixed_gamma_D=p_base.gamma_D, fixed_gamma_S=None)

    return {
        'sweep_gamma_D': df_gD,
        'sweep_gamma_S': df_gS,
        'timing_s': time.time() - t0,
        'note': 'MFG value at x=1 as gamma_D and gamma_S vary (other fixed at benchmark).',
    }


# ---------------------------------------------------------------------------
# Joint stress tests (alpha, Y0)
# ---------------------------------------------------------------------------

def run_stress_tests(grid_mode: str = 'COARSE') -> dict:
    """Joint stress test: (alpha, Y0) grid in {1.50,1.71,2.00} x {0,0.20,0.40}.

    Parameters
    ----------
    grid_mode : str

    Returns
    -------
    dict with 'table' DataFrame.
    """
    import dataclasses

    t0       = time.time()
    Nu       = _NU_MAP.get(grid_mode.upper(), 11)
    p_base   = params_mod.MFGParams()
    gp       = params_mod.get_grid_params(grid_mode)
    u_grid   = np.linspace(0.0, 2.0, Nu)

    alphas = [1.50, 1.71, 2.00]
    y0s    = [0.0, 0.20, 0.40]
    rows   = []

    for a in alphas:
        for y0_val in y0s:
            p = dataclasses.replace(p_base, alpha=a)
            x_arr, y_arr, _, _ = grids_mod.build_state_grid(p, gp)
            xi1 = _nearest_idx(x_arr, 1.0)
            yi0 = _nearest_idx(y_arr, y0_val)
            logger.info('Stress: alpha=%.2f  Y0=%.2f', a, y0_val)
            try:
                res = mfg_mod.solve_mfg(
                    p, gp, x_arr, y_arr, u_grid,
                    x0=1.0, y0=y0_val, init_type='delta',
                )
                v_mfg = float(res['V_mfg'][0, xi1, yi0])
                u_mfg = float(res['u_policy_mfg'][0, xi1, yi0])
                rows.append({'alpha': a, 'Y0': y0_val,
                             'V_mfg': v_mfg, 'u_mfg': u_mfg,
                             'converged': res['converged']})
            except Exception as exc:
                logger.warning('Stress alpha=%.2f Y0=%.2f failed: %s', a, y0_val, exc)
                rows.append({'alpha': a, 'Y0': y0_val,
                             'V_mfg': float('nan'), 'u_mfg': float('nan'),
                             'converged': False})

    df = pd.DataFrame(rows)
    return {
        'table': df,
        'timing_s': time.time() - t0,
        'note': 'Joint stress test: alpha x Y0 grid.  MFG equilibrium values.',
    }


# ---------------------------------------------------------------------------
# Aggregate exposure and systemic metrics
# ---------------------------------------------------------------------------

def compute_exposure_metrics(mfg_res: dict, p, gp, x_arr, y_arr) -> dict:
    """Compute aggregate exposure A_p_agg and systemic metrics.

    Parameters
    ----------
    mfg_res  : output dict from solve_mfg.
    p        : MFGParams.
    gp       : GridParams.
    x_arr, y_arr : grid arrays.

    Returns
    -------
    dict with 'A_p_agg_t', 'R_p', 'M_D', 'M_S'.
    """
    m_traj  = mfg_res['m_traj']       # (Nt+1, Nx, Ny)
    u_pol   = mfg_res['u_policy_mfg'] # (Nt+1, Nx, Ny)
    Nt_p1   = m_traj.shape[0]

    z_nodes, w_levy, _ = levy_mod.build_jump_quadrature(p, gp)
    A_p_list = np.array([levy_mod.compute_A_p(z_nodes, w_levy, q) for q in [1, 2, 3, 4]])

    gamma = float(getattr(p, 'gamma', 1.0))
    ey    = np.exp(y_arr)  # (Ny,)

    A_p_agg_t = np.zeros((Nt_p1, 4))
    for n in range(Nt_p1):
        m_n = m_traj[n]  # (Nx, Ny)
        u_n = u_pol[n]   # (Nx, Ny)
        h_n = np.exp(-gamma * u_n)  # (Nx, Ny)
        for pi, p_ord in enumerate([1, 2, 3, 4]):
            integrand = (ey[np.newaxis, :] ** p_ord) * (h_n ** p_ord) * m_n
            A_p_agg_t[n, pi] = A_p_list[pi] * float(np.sum(integrand))

    # Exposure under no-hedge (u=0, h=1): A_p_agg_nohedge_t
    A_p_agg_nohedge_t = np.zeros((Nt_p1, 4))
    for n in range(Nt_p1):
        m_n = m_traj[n]
        for pi, p_ord in enumerate([1, 2, 3, 4]):
            integrand = (ey[np.newaxis, :] ** p_ord) * m_n
            A_p_agg_nohedge_t[n, pi] = A_p_list[pi] * float(np.sum(integrand))

    # Exposure reduction R_p(t) for p=p_star=3 (index 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        R_p = np.where(
            A_p_agg_nohedge_t[:, 2] > 0,
            100.0 * (1.0 - A_p_agg_t[:, 2] / A_p_agg_nohedge_t[:, 2]),
            0.0,
        )

    return {
        'A_p_agg_t':        A_p_agg_t,
        'A_p_agg_nohedge_t': A_p_agg_nohedge_t,
        'R_p':              R_p,
        'M_D':              mfg_res['M_D'],
        'M_S':              mfg_res['M_S'],
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_mfg_results(V_mfg, u_pol, V_ind, x_arr, y_arr, grid_mode, filename='mfg_summary.png'):
    """2x2 summary: MFG vs independent value functions and policies at t=0."""
    _ensure_results()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    xi1 = _nearest_idx(x_arr, 1.0)
    xv_pts = np.array(_X_PTS)
    y_plot = y_arr

    for ax_row, xv in zip(axes, [0.40, 1.00]):
        xi = _nearest_idx(x_arr, xv)
        ax_v, ax_u = ax_row

        ax_v.plot(y_plot, V_ind[0, xi, :],  'b--', label='Independent')
        ax_v.plot(y_plot, V_mfg[0, xi, :],  'r-',  label='MFG')
        ax_v.set_title(f'V(0, x={xv:.2f}, y)')
        ax_v.set_xlabel('y')
        ax_v.legend()
        ax_v.grid(True, alpha=0.3)

        ax_u.plot(y_plot, u_pol[0, xi, :],  'r-',  label='u* MFG')
        ax_u.set_title(f'u*(0, x={xv:.2f}, y)')
        ax_u.set_xlabel('y')
        ax_u.legend()
        ax_u.grid(True, alpha=0.3)

    fig.suptitle(f'MFG Equilibrium vs Independent Insurer ({grid_mode})', fontsize=13)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120)
    plt.close(fig)
    logger.info('Saved %s', fpath)


def _plot_interaction_sweep(df_gD, df_gS, filename='mfg_interaction_sweep.png'):
    """Plot V(0,1,0) vs gamma_D and gamma_S."""
    _ensure_results()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))

    if 'gamma_D' in df_gD.columns:
        a1.plot(df_gD['gamma_D'], df_gD['V(0,1,0)'], 'o-b')
        a1.set_xlabel('γ_D')
        a1.set_title('V(0,1,0) vs γ_D')
        a1.grid(True, alpha=0.3)

    if 'gamma_S' in df_gS.columns:
        a2.plot(df_gS['gamma_S'], df_gS['V(0,1,0)'], 'o-r')
        a2.set_xlabel('γ_S')
        a2.set_title('V(0,1,0) vs γ_S')
        a2.grid(True, alpha=0.3)

    fig.suptitle('MFG Objective vs Interaction Strength', fontsize=12)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120)
    plt.close(fig)
    logger.info('Saved %s', fpath)


def _plot_residuals(residuals, filename='mfg_residuals.png'):
    """Plot MFG fixed-point L1 residuals across iterations."""
    _ensure_results()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(range(1, len(residuals) + 1), residuals, 'k-o', markersize=3)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('L1 Residual (log scale)')
    ax.set_title('MFG Fixed-Point Convergence')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120)
    plt.close(fig)
    logger.info('Saved %s', fpath)


# ---------------------------------------------------------------------------
# Save RESULTS.md
# ---------------------------------------------------------------------------

def _write_results_md(results_dict: dict, filepath: str):
    """Append MFG experiment results to RESULTS.md."""
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    lines = [
        '',
        '---',
        '',
        '# MFG Experiments (exp_2)',
        '',
        f'Grid mode: {results_dict.get("grid_mode", "COARSE")}',
        '',
    ]
    for k, v in results_dict.items():
        if k == 'grid_mode':
            continue
        lines.append(f'## {k}')
        lines.append('')
        if isinstance(v, dict):
            if 'note' in v:
                lines.append(f'> {v["note"]}')
                lines.append('')
            if 'timing_s' in v:
                lines.append(f'**Wall-clock:** {v["timing_s"]:.1f} s')
                lines.append('')
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, pd.DataFrame):
                    lines.append(f'### {sub_k}')
                    lines.append('')
                    lines.append(sub_v.to_markdown(index=False, floatfmt='.5f'))
                    lines.append('')
        lines.append('---')
        lines.append('')

    mode = 'a' if os.path.exists(filepath) else 'w'
    with open(filepath, mode) as fh:
        fh.write('\n'.join(lines))


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_all_mfg_experiments(grid_mode: str = 'COARSE') -> dict:
    """Run all exp_2 MFG experiments and save results.

    Parameters
    ----------
    grid_mode : str – 'COARSE', 'MEDIUM', or 'FINE'.

    Returns
    -------
    dict mapping experiment name -> results sub-dict.
    """
    _ensure_results()
    all_results = {'grid_mode': grid_mode}

    logger.info('===== EXP_2: MFG EXPERIMENTS  grid=%s =====', grid_mode)

    # 1. Table 3 MFG vs independent
    logger.info('--- Table 3 MFG ---')
    res_t3 = run_mfg_table3(grid_mode)
    all_results['table3_mfg'] = res_t3

    # Plot residuals
    if res_t3.get('residuals'):
        _plot_residuals(res_t3['residuals'])

    # 2. Multi-init robustness
    logger.info('--- Multi-init robustness ---')
    res_mi = run_mfg_multi_init(grid_mode)
    all_results['multi_init_robustness'] = res_mi

    # 3. Interaction sweeps
    logger.info('--- Interaction sweeps ---')
    res_sw = run_interaction_sweeps(grid_mode)
    all_results['interaction_sweeps'] = res_sw
    if 'sweep_gamma_D' in res_sw and 'sweep_gamma_S' in res_sw:
        _plot_interaction_sweep(res_sw['sweep_gamma_D'], res_sw['sweep_gamma_S'])

    # 4. Stress tests
    logger.info('--- Joint stress tests ---')
    res_st = run_stress_tests(grid_mode)
    all_results['stress_tests'] = res_st

    # Summary plot (MFG vs independent at benchmark)
    try:
        p_mfg  = params_mod.MFGParams()
        gp     = params_mod.get_grid_params(grid_mode)
        Nu     = _NU_MAP.get(grid_mode.upper(), 11)
        x_arr, y_arr, _, _ = grids_mod.build_state_grid(p_mfg, gp)
        u_grid = np.linspace(0.0, 2.0, Nu)

        import dataclasses
        p_ind  = dataclasses.replace(p_mfg, gamma_D=0.0, gamma_S=0.0)
        V_ind, _ = policy_iteration.solve_hjb(p_ind, gp, x_arr, y_arr, u_grid)
        mfg_res  = mfg_mod.solve_mfg(p_mfg, gp, x_arr, y_arr, u_grid,
                                      x0=1.0, y0=0.0, init_type='delta')
        _plot_mfg_results(mfg_res['V_mfg'], mfg_res['u_policy_mfg'],
                          V_ind, x_arr, y_arr, grid_mode)
    except Exception as exc:
        logger.warning('Summary plot failed: %s', exc)

    # Save results markdown
    md_path = os.path.join(_RESULTS_DIR, 'RESULTS.md')
    _write_results_md(all_results, md_path)
    logger.info('Results written to %s', md_path)

    return all_results


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'COARSE'
    run_all_mfg_experiments(grid_mode=mode)
