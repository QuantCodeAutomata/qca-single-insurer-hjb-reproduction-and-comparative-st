"""Grid construction for the catastrophe insurer HJB finite-difference solver.

State space
-----------
x  ∈ [-1, 3]      : normalised surplus (X process)
y  ∈ [-0.75, 0.75]: log exposure level (Y process)
t  ∈ [0, T]       : time

Control space
-------------
u  ∈ [0, 2]       : retention fraction / reinsurance control (Δ grid)
"""

from __future__ import annotations

import numpy as np

import dataclasses

from params import ModelParams, GridParams


def build_state_grid(p: ModelParams, gp: GridParams) -> dict:
    """Construct uniform grids for all state and control variables.

    Parameters
    ----------
    p : ModelParams
        Model parameters; only ``p.T`` (planning horizon) is used.
    gp : GridParams
        Grid configuration specifying the number of nodes in each dimension.

    Returns
    -------
    dict with keys:

    ``x``  : ndarray, shape ``(Nx,)``     – surplus grid on ``[-1, 3]``
    ``y``  : ndarray, shape ``(Ny,)``     – log-exposure grid on ``[-0.75, 0.75]``
    ``t``  : ndarray, shape ``(Nt+1,)``   – time grid on ``[0, T]``
    ``u``  : ndarray, shape ``(Nu+1,)``   – control grid on ``[0, 2]``
    ``dx`` : float  – surplus grid spacing
    ``dy`` : float  – log-exposure grid spacing
    ``dt`` : float  – time step
    ``du`` : float  – control grid spacing

    Notes
    -----
    *  All arrays use ``dtype=np.float64``.
    *  The time grid has ``Nt + 1`` nodes so that ``t[0] = 0`` and
       ``t[-1] = T`` with exactly ``Nt`` equal sub-intervals.
    *  The control grid similarly has ``Nu + 1`` nodes spanning ``[0, 2]``.
    """
    x = np.linspace(-1.0, 3.0, gp.Nx, dtype=np.float64)
    y = np.linspace(-0.75, 0.75, gp.Ny, dtype=np.float64)
    t = np.linspace(0.0, float(p.T), gp.Nt + 1, dtype=np.float64)
    u = np.linspace(0.0, 2.0, gp.Nu + 1, dtype=np.float64)

    dx = float(x[1] - x[0]) if gp.Nx > 1 else 0.0
    dy = float(y[1] - y[0]) if gp.Ny > 1 else 0.0
    dt = float(t[1] - t[0]) if gp.Nt > 0 else 0.0
    du = float(u[1] - u[0]) if gp.Nu > 0 else 0.0

    return {"x": x, "y": y, "t": t, "u": u,
            "dx": dx, "dy": dy, "dt": dt, "du": du}


def build_2d_indices(Nx: int, Ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Build bidirectional flat ↔ 2-D index maps for the (x, y) state space.

    The flat ordering follows row-major (C) convention:
    flat index  ``k = i * Ny + j``  corresponds to  ``(i, j)``.

    Parameters
    ----------
    Nx : int
        Number of nodes along the x (surplus) dimension.
    Ny : int
        Number of nodes along the y (log-exposure) dimension.

    Returns
    -------
    flat_to_2d : ndarray, shape ``(Nx*Ny, 2)``, dtype int64
        ``flat_to_2d[k]`` is ``[i, j]`` such that
        ``k = i * Ny + j``.  Row ``k`` gives the 2-D indices of the
        *k*-th flat node.

    idx_2d_to_flat : ndarray, shape ``(Nx, Ny)``, dtype int64
        ``idx_2d_to_flat[i, j]`` is the flat index ``i * Ny + j``.
        Provides O(1) lookup from a 2-D index pair to its flat position.

    Examples
    --------
    >>> flat_to_2d, idx_2d_to_flat = build_2d_indices(3, 4)
    >>> flat_to_2d[5]          # flat index 5 → (1, 1) in 3×4 grid
    array([1, 1])
    >>> int(idx_2d_to_flat[1, 1])   # (1, 1) → flat index 5
    5
    """
    N = Nx * Ny

    # flat_to_2d[k] = [i, j]  with  k = i*Ny + j
    k = np.arange(N, dtype=np.int64)
    flat_to_2d = np.stack([k // Ny, k % Ny], axis=1)

    # idx_2d_to_flat[i, j] = i*Ny + j  (row-major)
    idx_2d_to_flat = np.arange(N, dtype=np.int64).reshape(Nx, Ny)

    return flat_to_2d, idx_2d_to_flat


def make_grid(p: ModelParams, mode: str = 'MEDIUM') -> tuple:
    """Convenience wrapper: build state/control grid and a spacing-enriched GridParams.

    Parameters
    ----------
    p    : ModelParams – model parameters (uses ``p.T``).
    mode : {'FAST', 'MEDIUM', 'PAPER'} or a :class:`GridParams` instance.
           When a string is supplied the matching preset is used.

    Returns
    -------
    x_arr : ndarray (Nx,)
    y_arr : ndarray (Ny,)
    t_arr : ndarray (Nt+1,)
    gp    : GridParams with ``dx``, ``dy``, ``dt``, ``du`` populated.
    """
    from params import GridParams as _GP
    if isinstance(mode, _GP):
        gp_base = mode
    else:
        from params import get_grid_params
        gp_base = get_grid_params(mode)

    grids = build_state_grid(p, gp_base)
    gp = dataclasses.replace(
        gp_base,
        dx=grids['dx'],
        dy=grids['dy'],
        dt=grids['dt'],
        du=grids['du'],
    )
    return grids['x'], grids['y'], grids['t'], gp
