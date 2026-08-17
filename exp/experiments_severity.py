"""
Heavy-tail severity-family robustness experiments (exp_3).

Replaces the baseline tempered-Pareto mark law with matched lognormal and
heavy-tailed Weibull families, each calibrated to the baseline conditional
severity 95th-percentile, then checks whether the key directional conclusions
of exp_1 hold under every family.

Run directly::

    python exp/experiments_severity.py [COARSE|MEDIUM|FINE]

or import and call ``run_all_severity_experiments(grid_mode)``.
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
import severity_families as sf_mod

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-7s  %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

_X_PTS = [0.40, 1.00, 1.60]
_Y_PTS = [-0.20, 0.00, 0.20, 0.40]
_NU_MAP = {'COARSE': 11, 'MEDIUM': 21, 'FINE': 41}

# Undocumented shape parameters — explicitly chosen for reproducibility
# Lognormal: sigma_ln ∈ {0.75, 1.0}; Weibull: shape k ∈ {0.8, 0.7}
_LN_SIGMAS   = [1.0, 0.75]          # main + sensitivity
_WB_SHAPES   = [0.8, 0.7]           # main + sensitivity (k < 1 → heavy tail)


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
# Baseline 95th-percentile from tempered Pareto
# ---------------------------------------------------------------------------

def compute_baseline_q95(p, gp) -> float:
    """Compute the conditional severity 95th percentile for the baseline family.

    Uses the tempered Pareto CDF built in sf_mod.TemperedParetoFamily or
    a direct numerical integration over the Lévy density.

    Returns
    -------
    float : q95_TP – the baseline conditional 95th percentile.
    """
    z_nodes, w_levy, _ = levy_mod.build_jump_quadrature(p, gp)
    lambda_nu = float(np.sum(w_levy))

    # Conditional CDF: P(Z <= z) = (1/lambda_nu) * integral_{z_min}^{z} nu(dz')
    z_sorted = np.sort(z_nodes)
    nu_sorted = levy_mod.levy_density(z_sorted, p)

    # Use trapz to build cumulative integral
    z_min = float(getattr(p, 'z_min', 0.05))
    z_eval = np.concatenate([[z_min], z_sorted])
    nu_eval = np.concatenate([[levy_mod.levy_density(np.array([z_min]), p)[0]], nu_sorted])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(z_eval) * (nu_eval[:-1] + nu_eval[1:]))])
    cdf = cum / lambda_nu

    # Linear interpolation to find 0.95 quantile
    q95 = float(np.interp(0.95, cdf, z_eval))
    logger.info('Baseline tempered-Pareto q95 = %.6f  (lambda_nu=%.4f)', q95, lambda_nu)
    return q95


# ---------------------------------------------------------------------------
# Build all severity families for a given benchmark
# ---------------------------------------------------------------------------

def build_severity_configs(p, gp) -> list:
    """Build a list of (label, family) tuples covering all tested families.

    Convention: lambda_nu is held fixed at the baseline value so that only
    severity shape changes, not jump frequency.

    Returns
    -------
    list of (str, SeverityFamily) – label and family object.
    """
    z_nodes, w_levy, _ = levy_mod.build_jump_quadrature(p, gp)
    lambda_nu = float(np.sum(w_levy))
    q95_tp    = compute_baseline_q95(p, gp)

    configs = []

    # ── Baseline: tempered Pareto ──
    tp_family = sf_mod.TemperedParetoFamily(
        alpha=float(p.alpha),
        z_min=float(p.z_min),
        tau_J=float(p.tau_J),
        lambda_nu=lambda_nu,
    )
    configs.append(('TemperedPareto_base', tp_family))

    # ── Lognormal alternatives ──
    for sigma_ln in _LN_SIGMAS:
        label = f'Lognormal_sigma{sigma_ln:.2f}'
        fam = sf_mod.LognormalFamily(
            sigma_ln=sigma_ln,
            q95_target=q95_tp,
            lambda_nu=lambda_nu,
        )
        configs.append((label, fam))

    # ── Weibull alternatives ──
    for k in _WB_SHAPES:
        label = f'Weibull_k{k:.2f}'
        fam = sf_mod.WeibullFamily(
            k=k,
            q95_target=q95_tp,
            lambda_nu=lambda_nu,
        )
        configs.append((label, fam))

    return configs, q95_tp, lambda_nu


# ---------------------------------------------------------------------------
# Compute moments A_p for each family
# ---------------------------------------------------------------------------

def compute_family_moments(configs, gp, p_star: int = 3) -> pd.DataFrame:
    """Compute A_p for p in {1,2,3,4} for each severity family.

    Parameters
    ----------
    configs  : list of (label, SeverityFamily).
    gp       : GridParams.
    p_star   : int – primary moment order.

    Returns
    -------
    pd.DataFrame with columns ['family', 'A1', 'A2', 'A3', 'A4'].
    """
    z_min = float(getattr(gp, 'z_min', 0.05))
    z_max = float(gp.z_max)
    Nz    = int(gp.Nz)
    z_eval = np.linspace(z_min, z_max, max(Nz * 4, 1000))

    rows = []
    for label, fam in configs:
        w = fam.quadrature_weights(z_eval)
        A_p = {f'A{q}': float(np.sum(z_eval ** q * w)) for q in [1, 2, 3, 4]}
        A_p['family'] = label
        rows.append(A_p)

    df = pd.DataFrame(rows)[['family', 'A1', 'A2', 'A3', 'A4']]
    return df


# ---------------------------------------------------------------------------
# Solve HJB for each severity family
# ---------------------------------------------------------------------------

def run_severity_comparison(grid_mode: str = 'COARSE') -> dict:
    """Solve HJB for each severity family and compare hedge levels / value fns.

    Parameters
    ----------
    grid_mode : str – 'COARSE', 'MEDIUM', or 'FINE'.

    Returns
    -------
    dict with keys 'table_moments', 'table_hedge', 'table_value', 'timing_s'.
    """
    t0  = time.time()
    Nu  = _NU_MAP.get(grid_mode.upper(), 11)
    p   = params_mod.adjusted_benchmark()
    gp  = params_mod.get_grid_params(grid_mode)

    x_arr, y_arr, _, _ = grids_mod.build_state_grid(p, gp)
    u_grid = np.linspace(0.0, 2.0, Nu)

    logger.info('=== Severity-family comparison | grid=%s Nu=%d ===', grid_mode, Nu)

    configs, q95_tp, lambda_nu = build_severity_configs(p, gp)
    logger.info('Baseline q95_TP=%.5f  lambda_nu=%.5f', q95_tp, lambda_nu)

    # Moment table
    df_moments = compute_family_moments(configs, gp)
    logger.info('Moments:\n%s', df_moments.to_string(index=False))

    # HJB solve for each family
    hedge_rows = []
    value_rows = []

    for label, fam in configs:
        logger.info('  Solving HJB for family: %s', label)
        try:
            V, u_pol = policy_iteration.solve_hjb(
                p, gp, x_arr, y_arr, u_grid,
                store_full=False,
                severity_family=fam,
            )
            u_t0 = u_pol[0]  # (Nx, Ny)
            V_t0 = V[0]      # (Nx, Ny)

            u_tab = _extract_u_table(u_t0, x_arr, y_arr, _X_PTS, _Y_PTS)
            v_row = _extract_v_row(V_t0, x_arr, y_arr, 1.0, _Y_PTS)

            for i, xv in enumerate(_X_PTS):
                row = {'family': label, 'x': xv}
                for j, yv in enumerate(_Y_PTS):
                    row[f'u*_y{yv:.2f}'] = float(u_tab[i, j])
                hedge_rows.append(row)

            row_v = {'family': label}
            for j, yv in enumerate(_Y_PTS):
                row_v[f'V_y{yv:.2f}'] = float(v_row[j])
            value_rows.append(row_v)

        except Exception as exc:
            logger.warning('HJB solve failed for %s: %s', label, exc)

    df_hedge = pd.DataFrame(hedge_rows)
    df_value = pd.DataFrame(value_rows)

    return {
        'table_moments': df_moments,
        'table_hedge':   df_hedge,
        'table_value':   df_value,
        'q95_tp':        q95_tp,
        'lambda_nu':     lambda_nu,
        'timing_s':      time.time() - t0,
        'note': (
            f'Tempered Pareto q95={q95_tp:.4f}, lambda_nu={lambda_nu:.4f}. '
            f'Lognormal sigma_ln={_LN_SIGMAS}. '
            f'Weibull shape k={_WB_SHAPES}. '
            'All families matched to baseline p95. '
            'lambda_nu held fixed across families (frequency held constant).'
        ),
    }


# ---------------------------------------------------------------------------
# Qualitative robustness checks
# ---------------------------------------------------------------------------

def verify_qualitative_robustness(df_hedge: pd.DataFrame) -> dict:
    """Check that u*(0,x,y) rises with y and falls with x for every family.

    Parameters
    ----------
    df_hedge : hedge table from run_severity_comparison.

    Returns
    -------
    dict with boolean flags per family.
    """
    results = {}
    families = df_hedge['family'].unique() if 'family' in df_hedge.columns else []
    for fam in families:
        sub = df_hedge[df_hedge['family'] == fam]
        rises_with_y = []   # at each x: u*(y_max) >= u*(y_min)
        falls_with_x = []   # at each y: u*(x_low) >= u*(x_high)

        for _, row in sub.iterrows():
            u_vals = [row.get(f'u*_y{yv:.2f}', np.nan) for yv in _Y_PTS]
            u_vals = [v for v in u_vals if not np.isnan(v)]
            if len(u_vals) >= 2:
                rises_with_y.append(u_vals[-1] >= u_vals[0])

        u_col = f'u*_y{_Y_PTS[1]:.2f}'  # y=0 column
        if u_col in df_hedge.columns:
            u_x_vals = sub[u_col].values
            if len(u_x_vals) >= 2:
                falls_with_x.append(u_x_vals[0] >= u_x_vals[-1])

        results[fam] = {
            'u_rises_with_y': all(rises_with_y) if rises_with_y else None,
            'u_falls_with_x': all(falls_with_x) if falls_with_x else None,
        }
    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_family_hedges(df_hedge, filename='severity_hedge_comparison.png'):
    """Bar chart of u*(0, x, y) across families at key state points."""
    _ensure_results()
    if df_hedge.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    families = df_hedge['family'].unique()
    colors   = plt.cm.tab10(np.linspace(0, 1, len(families)))

    for ax, xv in zip(axes, _X_PTS):
        sub = df_hedge[df_hedge['x'] == xv] if 'x' in df_hedge.columns else pd.DataFrame()
        if sub.empty:
            continue
        cols = [f'u*_y{yv:.2f}' for yv in _Y_PTS if f'u*_y{yv:.2f}' in sub.columns]
        yv_labels = [f'y={yv:.2f}' for yv in _Y_PTS if f'u*_y{yv:.2f}' in sub.columns]

        x_ticks = np.arange(len(cols))
        bar_w   = 0.8 / max(len(families), 1)
        for fi, (fam, clr) in enumerate(zip(families, colors)):
            row = sub[sub['family'] == fam]
            if row.empty:
                continue
            u_vals = [float(row.iloc[0].get(c, 0.0)) for c in cols]
            ax.bar(x_ticks + fi * bar_w, u_vals, bar_w, label=fam, color=clr, alpha=0.75)

        ax.set_xticks(x_ticks + bar_w * (len(families) - 1) / 2)
        ax.set_xticklabels(yv_labels, fontsize=8, rotation=20)
        ax.set_title(f'x={xv:.2f}')
        ax.set_ylabel('u*(0, x, y)')
        ax.grid(True, alpha=0.3, axis='y')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(families),
               fontsize=7, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle('Severity-Family Robustness: Optimal Hedge u*(0, x, y)', fontsize=12)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120, bbox_inches='tight')
    plt.close(fig)
    logger.info('Saved %s', fpath)


def _plot_family_values(df_value, filename='severity_value_comparison.png'):
    """Line plot of V(0, 1, y) across families."""
    _ensure_results()
    if df_value.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    families = df_value['family'].unique()
    cols = [f'V_y{yv:.2f}' for yv in _Y_PTS if f'V_y{yv:.2f}' in df_value.columns]
    yv_labels = [f'{yv:.2f}' for yv in _Y_PTS if f'V_y{yv:.2f}' in df_value.columns]

    for fam in families:
        row = df_value[df_value['family'] == fam]
        if row.empty:
            continue
        v_vals = [float(row.iloc[0].get(c, np.nan)) for c in cols]
        ax.plot(_Y_PTS[:len(v_vals)], v_vals, 'o-', label=fam)

    ax.set_xlabel('y')
    ax.set_ylabel('V(0, 1, y)')
    ax.set_title('Value Function at x=1 by Severity Family')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120)
    plt.close(fig)
    logger.info('Saved %s', fpath)


def _plot_moments(df_moments, filename='severity_moments.png'):
    """Bar chart of A_p moments across families."""
    _ensure_results()
    if df_moments.empty:
        return

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    families = df_moments['family'].values
    x_pos = np.arange(len(families))

    for ax, col in zip(axes, ['A1', 'A2', 'A3', 'A4']):
        if col in df_moments.columns:
            ax.bar(x_pos, df_moments[col].values, color='steelblue', alpha=0.75)
            ax.set_title(col)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(families, rotation=40, ha='right', fontsize=6)
            ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Severity Family Moments A_p = ∫ z^p ν(dz)', fontsize=11)
    plt.tight_layout()
    fpath = os.path.join(_RESULTS_DIR, filename)
    fig.savefig(fpath, dpi=120, bbox_inches='tight')
    plt.close(fig)
    logger.info('Saved %s', fpath)


# ---------------------------------------------------------------------------
# Save RESULTS.md section
# ---------------------------------------------------------------------------

def _write_results_md(results_dict: dict, filepath: str):
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    lines = [
        '',
        '---',
        '',
        '# Severity-Family Robustness Experiments (exp_3)',
        '',
        f'Grid mode: {results_dict.get("grid_mode", "COARSE")}',
        '',
        '## Undocumented Shape Parameters (paper omits these)',
        '',
        f'- Lognormal σ_ln: {_LN_SIGMAS}  (mu solved to match baseline p95)',
        f'- Weibull shape k: {_WB_SHAPES}  (scale solved to match baseline p95)',
        '- Jump frequency λ_ν held **fixed** across families (isolates severity effect)',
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
            if 'robustness_flags' in v:
                lines.append('### Qualitative Robustness Flags')
                lines.append('')
                for fam_key, flags in v['robustness_flags'].items():
                    lines.append(f'- **{fam_key}**: u rises with y = '
                                 f'{flags.get("u_rises_with_y")}, '
                                 f'u falls with x = {flags.get("u_falls_with_x")}')
                lines.append('')

        lines.append('---')
        lines.append('')

    mode = 'a' if os.path.exists(filepath) else 'w'
    with open(filepath, mode) as fh:
        fh.write('\n'.join(lines))


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_all_severity_experiments(grid_mode: str = 'COARSE') -> dict:
    """Run all exp_3 severity-family robustness experiments.

    Parameters
    ----------
    grid_mode : str – 'COARSE', 'MEDIUM', or 'FINE'.

    Returns
    -------
    dict mapping experiment name -> results sub-dict.
    """
    _ensure_results()
    all_results = {'grid_mode': grid_mode}

    logger.info('===== EXP_3: SEVERITY ROBUSTNESS  grid=%s =====', grid_mode)

    # Main comparison
    logger.info('--- Severity comparison (HJB per family) ---')
    res_cmp = run_severity_comparison(grid_mode)
    all_results['severity_comparison'] = res_cmp

    # Plots
    _plot_moments(res_cmp.get('table_moments', pd.DataFrame()))
    _plot_family_hedges(res_cmp.get('table_hedge', pd.DataFrame()))
    _plot_family_values(res_cmp.get('table_value', pd.DataFrame()))

    # Qualitative robustness check
    if 'table_hedge' in res_cmp and not res_cmp['table_hedge'].empty:
        flags = verify_qualitative_robustness(res_cmp['table_hedge'])
        all_results['severity_comparison']['robustness_flags'] = flags
        logger.info('Qualitative robustness: %s', flags)

    # Save results
    md_path = os.path.join(_RESULTS_DIR, 'RESULTS.md')
    _write_results_md(all_results, md_path)
    logger.info('Severity results appended to %s', md_path)

    return all_results


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'COARSE'
    run_all_severity_experiments(grid_mode=mode)
