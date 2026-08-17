"""
Results reporting and plot generation for single-insurer HJB experiments.

All plotting functions write to files (Agg backend) and do not display
interactively.  All DataFrame constructors return tidy, publication-ready
tables.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Table constructors
# ---------------------------------------------------------------------------

def make_table2_dataframe(u_values, x_pts, y_pts, u_grid):
    """
    Create a Table 2 formatted DataFrame of optimal hedge ratios u*(0, x, y).

    Parameters
    ----------
    u_values : array-like, shape (len(x_pts), len(y_pts))
        Optimal control values u*(0, x, y) at each (x, y) benchmark point.
    x_pts : sequence of float
        Capital-ratio levels, e.g. [0.40, 1.00, 1.60].  Used as row index.
    y_pts : sequence of float
        Demand-surge levels, e.g. [-0.20, 0.00, 0.20, 0.40].  Used as columns.
    u_grid : array-like
        Full control grid (used to round displayed values to the nearest grid
        point for consistency with the HJB output).

    Returns
    -------
    pd.DataFrame
        Rows indexed by x values (labelled 'x \\ y'), columns are y values.
    """
    u_arr   = np.asarray(u_values, dtype=float)
    u_grid  = np.asarray(u_grid,   dtype=float)

    # Snap each value to the nearest grid point so printed values are exact
    snapped = np.empty_like(u_arr)
    for i in range(u_arr.shape[0]):
        for j in range(u_arr.shape[1]):
            idx = int(np.argmin(np.abs(u_grid - u_arr[i, j])))
            snapped[i, j] = u_grid[idx]

    col_labels = [f'{y:.2f}' for y in y_pts]
    row_labels = [f'{x:.2f}' for x in x_pts]
    df = pd.DataFrame(snapped, index=row_labels, columns=col_labels)
    df.index.name   = 'x \\ y'
    df.columns.name = 'y'
    return df


def make_table3_dataframe(V_ind, V_mfg, y_pts):
    """
    Create a Table 3 formatted DataFrame comparing independent and MFG values.

    Parameters
    ----------
    V_ind : array-like, shape (len(y_pts),)
        V(0, 1, y) for the independent-insurer (single-agent) solution.
    V_mfg : array-like, shape (len(y_pts),)
        V(0, 1, y) for the mean-field game equilibrium solution.
    y_pts : sequence of float
        Demand-surge grid points, e.g. [-0.20, 0.00, 0.20, 0.40].

    Returns
    -------
    pd.DataFrame
        Columns: ['y', 'V_independent', 'V_mfg', 'delta_V'].
    """
    V_ind = np.asarray(V_ind, dtype=float)
    V_mfg = np.asarray(V_mfg, dtype=float)
    df = pd.DataFrame({
        'y':            np.asarray(y_pts, dtype=float),
        'V_independent': V_ind,
        'V_mfg':         V_mfg,
        'delta_V':       V_mfg - V_ind,
    })
    return df


# ---------------------------------------------------------------------------
# Comparative-statics plots
# ---------------------------------------------------------------------------

def plot_comparative_statics(sweep_results, param_name, save_path):
    """
    Plot u*(0, 1, y) vs a single swept parameter for multiple y levels.

    Parameters
    ----------
    sweep_results : dict
        Must contain:
          - ``param_name``: sequence of parameter values on the x-axis.
          - 'u_star': 1-D or 2-D array.
              * 1-D (n_param,): single y level.
              * 2-D (n_param, n_y): multiple y levels; ``y_labels`` key gives
                string labels.
          - 'y_labels' (optional): list of str labels for y levels.
    param_name : str
        Name of the swept parameter (used for axis label and title).
    save_path : str
        Full file path for the saved PNG.
    """
    param_vals = np.asarray(sweep_results[param_name], dtype=float)
    u_star     = np.asarray(sweep_results['u_star'],   dtype=float)
    y_labels   = sweep_results.get('y_labels', None)

    fig, ax = plt.subplots(figsize=(7, 4))

    if u_star.ndim == 1:
        ax.plot(param_vals, u_star, marker='o', linewidth=1.5)
    else:
        n_y = u_star.shape[1]
        labels = y_labels if y_labels is not None else [f'y_{k}' for k in range(n_y)]
        for k in range(n_y):
            ax.plot(param_vals, u_star[:, k], marker='o', linewidth=1.5,
                    label=f'y = {labels[k]}')
        ax.legend(fontsize=8, ncol=2)

    ax.set_xlabel(param_name, fontsize=11)
    ax.set_ylabel(r'$u^*(0,\,1,\,y)$', fontsize=11)
    ax.set_title(f'Comparative statics: {param_name}', fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tail-family comparison plot
# ---------------------------------------------------------------------------

def plot_tail_family_comparison(results_by_family, save_path):
    """
    Compare optimal hedge patterns across different severity tail families.

    Parameters
    ----------
    results_by_family : dict[str, dict]
        Keys are family names (e.g. 'Pareto', 'LogNormal', 'Weibull').
        Each value is a dict with:
          - 'y_pts'  : sequence of float demand-surge levels.
          - 'u_star' : sequence of float u*(0, 1, y) values.
    save_path : str
        Full file path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    markers = ['o', 's', '^', 'D', 'v', '<', '>']
    for k, (family, data) in enumerate(results_by_family.items()):
        y_pts  = np.asarray(data['y_pts'],  dtype=float)
        u_star = np.asarray(data['u_star'], dtype=float)
        ax.plot(y_pts, u_star,
                marker=markers[k % len(markers)],
                linewidth=1.5, label=family)

    ax.set_xlabel('Demand-surge level y', fontsize=11)
    ax.set_ylabel(r'$u^*(0,\,1,\,y)$', fontsize=11)
    ax.set_title('Optimal hedge by severity tail family', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# RESULTS.md writer
# ---------------------------------------------------------------------------

def save_results_md(all_results, filepath='results/RESULTS.md'):
    """
    Write a formatted RESULTS.md summarising all experiment outputs.

    Parameters
    ----------
    all_results : dict
        Top-level keys are experiment names (strings).  Values are sub-dicts
        that may contain:
          - 'table'         : pd.DataFrame  → rendered as Markdown table.
          - 'is_degenerate' : bool          → printed as pass/fail.
          - 'gain'          : float         → printed as percentage.
          - 'elasticity'    : dict          → key/value pairs printed.
          - 'timing_s'      : float         → printed in seconds.
          - 'note'          : str           → free-text remark.
    filepath : str
        Destination file path.
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

    lines = [
        '# Experiment Results — Single-Insurer HJB',
        '',
        'Auto-generated by `exp/experiments_single.py`.',
        '',
    ]

    for exp_name, res in all_results.items():
        lines.append(f'## {exp_name}')
        lines.append('')

        if 'note' in res:
            lines.append(f'> {res["note"]}')
            lines.append('')

        if 'timing_s' in res:
            lines.append(f'**Wall-clock time:** {res["timing_s"]:.1f} s')
            lines.append('')

        if 'is_degenerate' in res:
            status = '⚠ DEGENERATE (u* ≈ 0)' if res['is_degenerate'] else '✓ non-degenerate'
            lines.append(f'**Degeneracy check:** {status}')
            lines.append('')

        if 'gain' in res:
            lines.append(f'**Dynamic-vs-static gain G:** {res["gain"]:.4f} %')
            lines.append('')

        if 'elasticity' in res:
            lines.append('**Hedge elasticity:**')
            lines.append('')
            el = res['elasticity']
            for k, v in el.items():
                if isinstance(v, float):
                    lines.append(f'- `{k}`: {v:.6f}')
                else:
                    lines.append(f'- `{k}`: {v}')
            lines.append('')

        if 'table' in res:
            df = res['table']
            lines.append(df.to_markdown(floatfmt='.4f'))
            lines.append('')

        # Any extra DataFrames stored under 'sweep_<name>'
        for key, val in res.items():
            if isinstance(val, pd.DataFrame) and key.startswith('sweep_'):
                label = key.replace('sweep_', '').replace('_', ' ')
                lines.append(f'### Sweep: {label}')
                lines.append('')
                lines.append(val.to_markdown(index=False, floatfmt='.4f'))
                lines.append('')

        lines.append('---')
        lines.append('')

    with open(filepath, 'w') as fh:
        fh.write('\n'.join(lines))
