"""
HJB finite-difference operator assembly for the catastrophe insurer model.

Implements the monotone upwind scheme from Appendix B:
  - Upwind drift in x with effective drift beta_eff = b(x,y,u) + tilde_ell(y,u)
  - Upwind drift in y with OU mean-reversion
  - Central diffusion in both x and y
  - Explicit nonlocal jump term via linear interpolation

The fixed-policy linear system A(u) V^n = rhs is assembled as a CSR sparse
matrix; solved externally via scipy.sparse.linalg.

Custom implementation – Context7 found no library equivalent for
control-dependent nonlocal HJB operators with jump-diffusion generators.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Tuple


# ---------------------------------------------------------------------------
# Local operator: sparse matrix assembly
# ---------------------------------------------------------------------------

def assemble_local_operator(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    p,
    gp,
    A1: float,
) -> sp.csr_matrix:
    """Build the fixed-policy local operator matrix for the backward Euler step.

    The system is (1/dt - δ)I + L_local^u  acting on  V^n, where:

        L_local^u V = beta_eff * V_x (upwind)
                    + sigma_X^2/2 * V_xx (central)
                    + ky * V_y (upwind)
                    + sigma_I^2/2 * V_yy (central)

    with effective drift:
        beta_eff(x_i, y_j, u_ij) = r*x_i + pi_0 - chi*u²/2 + exp(y_j)*h(u)*A_1

    Neumann boundary conditions (ghost nodes): V_{-1,j}=V_{0,j}, V_{Nx,j}=V_{Nx-1,j},
    and similarly at y boundaries.

    Parameters
    ----------
    x_arr    : (Nx,) surplus grid
    y_arr    : (Ny,) log-exposure grid
    u_policy : (Nx, Ny) current policy values (floats)
    p        : ModelParams
    gp       : GridParams (must have dx, dy, dt populated)
    A1       : float – first Lévy moment integral_z a(z) nu(dz)

    Returns
    -------
    A : csr_matrix of shape (Nx*Ny, Nx*Ny)
    """
    Nx, Ny = len(x_arr), len(y_arr)
    N  = Nx * Ny
    dx, dy, dt = gp.dx, gp.dy, gp.dt

    r      = float(getattr(p, 'r',      0.03))
    pi_0   = float(getattr(p, 'pi_0',   0.08))
    chi    = float(getattr(p, 'chi',    0.04))
    gamma  = float(getattr(p, 'gamma',  1.00))
    sigma_X = float(getattr(p, 'sigma_X', 0.10))
    sigma_I = float(getattr(p, 'sigma_I', 0.20))
    kappa  = float(getattr(p, 'kappa',  7.07))
    vartheta = float(getattr(p, 'vartheta', 0.0))
    delta  = float(getattr(p, 'delta',  0.03))

    sx2 = sigma_X**2 / (2.0 * dx**2)
    sy2 = sigma_I**2 / (2.0 * dy**2)
    inv_dt = 1.0 / dt

    # Precompute h(u) and exp(y)
    h_pol  = np.exp(-gamma * u_policy)          # (Nx, Ny)
    exp_y  = np.exp(y_arr)[np.newaxis, :]       # (1, Ny)
    tilde_ell = exp_y * h_pol * A1              # (Nx, Ny)

    # Effective x-drift
    x_col = x_arr[:, np.newaxis]               # (Nx, 1)
    beta  = r * x_col + pi_0 - chi * u_policy**2 / 2.0 + tilde_ell  # (Nx, Ny)
    bp    = np.maximum(beta, 0.0)              # upwind: positive part
    bm    = np.minimum(beta, 0.0)              # upwind: negative part

    # OU y-drift
    ky    = kappa * (vartheta - y_arr)          # (Ny,)
    kyp   = np.maximum(ky, 0.0)               # (Ny,)
    kym   = np.minimum(ky, 0.0)               # (Ny,)

    # Diagonal entries
    diag_x = (bp - bm) / dx + sigma_X**2 / dx**2   # |beta|/dx + σ²/dx²  (Nx, Ny)
    diag_y = (kyp - kym) / dy + sigma_I**2 / dy**2  # |ky|/dy + σ²/dy²   (Ny,)

    diag_val = ((inv_dt + delta)
                + diag_x
                + diag_y[np.newaxis, :])             # (Nx, Ny)

    # Off-diagonal coefficients (non-negative after Neumann BC folding)
    c_xp = bp  / dx + sx2   # coefficient for V_{i+1,j}   (Nx, Ny)
    c_xm = (-bm) / dx + sx2 # coefficient for V_{i-1,j}   (Nx, Ny)  ≥ 0
    c_yp = kyp / dy + sy2   # coefficient for V_{i,j+1}   (Ny,)
    c_ym = (-kym) / dy + sy2 # coefficient for V_{i,j-1}  (Ny,)  ≥ 0

    # Build sparse matrix (COO format)
    rows, cols, data = [], [], []

    for i in range(Nx):
        for j in range(Ny):
            k = i * Ny + j

            # Diagonal
            d = float(diag_val[i, j])
            # Neumann: fold boundary contributions into diagonal
            if i == 0:
                d += float(c_xm[i, j])      # V_{-1,j} = V_{0,j}
            if i == Nx - 1:
                d += float(c_xp[i, j])      # V_{Nx,j} = V_{Nx-1,j}
            if j == 0:
                d += float(c_ym[j])          # V_{i,-1} = V_{i,0}
            if j == Ny - 1:
                d += float(c_yp[j])          # V_{i,Ny} = V_{i,Ny-1}

            rows.append(k); cols.append(k); data.append(d)

            # V_{i+1,j}
            if i < Nx - 1:
                rows.append(k); cols.append((i+1)*Ny + j)
                data.append(-float(c_xp[i, j]))

            # V_{i-1,j}
            if i > 0:
                rows.append(k); cols.append((i-1)*Ny + j)
                data.append(-float(c_xm[i, j]))

            # V_{i,j+1}
            if j < Ny - 1:
                rows.append(k); cols.append(i*Ny + j + 1)
                data.append(-float(c_yp[j]))

            # V_{i,j-1}
            if j > 0:
                rows.append(k); cols.append(i*Ny + j - 1)
                data.append(-float(c_ym[j]))

    A = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    return A


def assemble_local_operator_fast(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    p,
    gp,
    A1: float,
) -> sp.csr_matrix:
    """Vectorised version of :func:`assemble_local_operator` (no Python loops).

    Uses numpy advanced indexing to build the COO arrays directly.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    N  = Nx * Ny
    dx, dy, dt = gp.dx, gp.dy, gp.dt

    r       = float(getattr(p, 'r',       0.03))
    pi_0    = float(getattr(p, 'pi_0',    0.08))
    chi     = float(getattr(p, 'chi',     0.04))
    gamma   = float(getattr(p, 'gamma',   1.00))
    sigma_X = float(getattr(p, 'sigma_X', 0.10))
    sigma_I = float(getattr(p, 'sigma_I', 0.20))
    kappa   = float(getattr(p, 'kappa',   7.07))
    vartheta = float(getattr(p, 'vartheta', 0.0))
    delta   = float(getattr(p, 'delta',   0.03))

    sx2 = sigma_X**2 / (2.0 * dx**2)
    sy2 = sigma_I**2 / (2.0 * dy**2)
    inv_dt = 1.0 / dt

    # Precompute
    h_pol     = np.exp(-gamma * u_policy)              # (Nx, Ny)
    exp_y_row = np.exp(y_arr)[np.newaxis, :]           # (1, Ny)
    tilde_ell = exp_y_row * h_pol * A1                 # (Nx, Ny)

    x_col  = x_arr[:, np.newaxis]
    beta   = r * x_col + pi_0 - chi * u_policy**2 / 2.0 + tilde_ell
    bp     = np.maximum(beta, 0.0)
    bm     = np.minimum(beta, 0.0)

    ky     = kappa * (vartheta - y_arr)                # (Ny,)
    kyp    = np.maximum(ky, 0.0)
    kym    = np.minimum(ky, 0.0)

    c_xp   = bp / dx + sx2                             # (Nx, Ny)
    c_xm   = (-bm) / dx + sx2                          # (Nx, Ny)
    c_yp   = kyp / dy + sy2                             # (Ny,)
    c_ym   = (-kym) / dy + sy2                          # (Ny,)

    diag_x = bp / dx + (-bm) / dx + sigma_X**2 / dx**2
    diag_y = kyp / dy + (-kym) / dy + sigma_I**2 / dy**2
    diag   = inv_dt + delta + diag_x + diag_y[np.newaxis, :]  # (Nx, Ny)

    # Fold Neumann BCs into diagonal
    diag[0,  :] += c_xm[0,  :]
    diag[-1, :] += c_xp[-1, :]
    diag[:,  0] += c_ym[0]
    diag[:, -1] += c_yp[-1]

    # Row/col indices for each contribution
    ii, jj = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')
    k_flat = (ii * Ny + jj).ravel()   # (N,)

    row_all, col_all, dat_all = [], [], []

    # Diagonal
    row_all.append(k_flat); col_all.append(k_flat)
    dat_all.append(diag.ravel())

    # V_{i+1,j}
    mask = ii < Nx - 1
    row_all.append(k_flat[mask.ravel()]); col_all.append(((ii+1)*Ny + jj).ravel()[mask.ravel()])
    dat_all.append(-c_xp.ravel()[mask.ravel()])

    # V_{i-1,j}
    mask = ii > 0
    row_all.append(k_flat[mask.ravel()]); col_all.append(((ii-1)*Ny + jj).ravel()[mask.ravel()])
    dat_all.append(-c_xm.ravel()[mask.ravel()])

    # V_{i,j+1}
    mask = jj < Ny - 1
    row_all.append(k_flat[mask.ravel()]); col_all.append((ii*Ny + jj+1).ravel()[mask.ravel()])
    dat_all.append(-np.broadcast_to(c_yp, (Nx, Ny)).ravel()[mask.ravel()])

    # V_{i,j-1}
    mask = jj > 0
    row_all.append(k_flat[mask.ravel()]); col_all.append((ii*Ny + jj-1).ravel()[mask.ravel()])
    dat_all.append(-np.broadcast_to(c_ym, (Nx, Ny)).ravel()[mask.ravel()])

    rows = np.concatenate(row_all)
    cols = np.concatenate(col_all)
    data = np.concatenate(dat_all)

    A = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    return A


# ---------------------------------------------------------------------------
# Nonlocal jump contribution
# ---------------------------------------------------------------------------

def _interp_x_shifted(V_col: np.ndarray, frac_shift: float) -> np.ndarray:
    """Interpolate V_col at x_arr - delta using monotone linear interpolation.

    Given V_col[i] = V(x_i), returns V(x_i - delta) for all i, where
    delta = frac_shift * dx.  Out-of-domain values are clamped to the
    boundary (Neumann extrapolation).

    Parameters
    ----------
    V_col      : (Nx,) – values on the uniform x grid
    frac_shift : float – shift in units of grid spacing (delta/dx ≥ 0)

    Returns
    -------
    ndarray (Nx,)
    """
    Nx = len(V_col)
    i_lo_f = np.arange(Nx, dtype=np.float64) - frac_shift  # shifted float index
    i_lo   = np.clip(np.floor(i_lo_f).astype(np.int32), 0, Nx - 1)
    i_hi   = np.clip(i_lo + 1, 0, Nx - 1)
    alpha  = np.clip(i_lo_f - np.floor(i_lo_f), 0.0, 1.0)  # weight for i_hi
    return (1.0 - alpha) * V_col[i_lo] + alpha * V_col[i_hi]


def compute_jump_rhs(
    V_next: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    gamma: float,
    dx: float,
) -> Tuple[np.ndarray, float]:
    """Compute the explicit nonlocal jump contribution for the RHS.

    Returns:
        jump_interp : (Nx, Ny) – sum_k w_k * V_interp(x_i - ell_{ijk}, y_j)
        lambda_nu_q : float   – sum_k w_k  (quadrature total intensity)

    The full jump term contribution to the RHS of the linear system is:
        jump_interp - lambda_nu_q * V_next_{i,j}

    Parameters
    ----------
    V_next   : (Nx, Ny) – V at the next (later) time step
    x_arr    : (Nx,)
    y_arr    : (Ny,)
    u_policy : (Nx, Ny) – control policy values
    z_nodes  : (Nz,) – Lévy quadrature nodes
    w_levy   : (Nz,) – Lévy quadrature weights (w = w_GL * nu(z))
    gamma    : float  – severity reduction exponent
    dx       : float  – surplus grid spacing

    Returns
    -------
    jump_interp : (Nx, Ny)
    lambda_nu_q : float
    """
    Nx, Ny = len(x_arr), len(y_arr)
    Nz     = len(z_nodes)
    lambda_nu_q = float(np.sum(w_levy))
    jump_interp = np.zeros((Nx, Ny), dtype=np.float64)

    for j in range(Ny):
        exp_yj = float(np.exp(y_arr[j]))
        V_col  = V_next[:, j]                  # (Nx,)
        for l_idx in range(Nx):
            u_ij = float(u_policy[l_idx, j])
            h_ij = float(np.exp(-gamma * u_ij))
            acc  = 0.0
            for k in range(Nz):
                delta     = exp_yj * float(z_nodes[k]) * h_ij
                frac      = delta / dx
                # scalar interpolation at x_arr[l_idx] - delta
                i_lo_f    = float(l_idx) - frac
                i_lo      = max(0, min(Nx - 1, int(np.floor(i_lo_f))))
                i_hi      = max(0, min(Nx - 1, i_lo + 1))
                alpha_hi  = max(0.0, min(1.0, i_lo_f - np.floor(i_lo_f)))
                v_interp  = (1.0 - alpha_hi) * V_col[i_lo] + alpha_hi * V_col[i_hi]
                acc      += float(w_levy[k]) * v_interp
            jump_interp[l_idx, j] = acc

    return jump_interp, lambda_nu_q


def compute_jump_rhs_vectorized(
    V_next: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    gamma: float,
    dx: float,
) -> Tuple[np.ndarray, float]:
    """Vectorised (numpy-only) version of :func:`compute_jump_rhs`.

    Loops over j (Ny), vectorises over (i, k) using numpy broadcasting.
    Substantially faster than the pure-Python triple loop.

    Returns
    -------
    jump_interp : (Nx, Ny)
    lambda_nu_q : float
    """
    Nx, Ny = len(x_arr), len(y_arr)
    Nz     = len(z_nodes)
    lambda_nu_q = float(np.sum(w_levy))
    jump_interp = np.zeros((Nx, Ny), dtype=np.float64)
    i_idx       = np.arange(Nx, dtype=np.float64)  # (Nx,)

    for j in range(Ny):
        exp_yj  = float(np.exp(y_arr[j]))
        V_col   = V_next[:, j]                       # (Nx,)
        h_vec   = np.exp(-gamma * u_policy[:, j])    # (Nx,)

        # delta_{i,k} = exp_yj * z[k] * h[i]  →  shape (Nx, Nz)
        delta = exp_yj * np.outer(h_vec, z_nodes)    # (Nx, Nz)
        frac  = delta / dx                            # (Nx, Nz)

        # Float index into x_arr after shift: i - frac
        i_lo_f = i_idx[:, np.newaxis] - frac         # (Nx, Nz)
        i_lo   = np.clip(np.floor(i_lo_f).astype(np.int32), 0, Nx - 1)
        i_hi   = np.clip(i_lo + 1, 0, Nx - 1)
        alpha  = np.clip(i_lo_f - np.floor(i_lo_f), 0.0, 1.0)

        v_lo   = V_col[i_lo]      # (Nx, Nz)
        v_hi   = V_col[i_hi]      # (Nx, Nz)
        v_int  = (1.0 - alpha) * v_lo + alpha * v_hi  # (Nx, Nz)

        # Weighted sum over k
        jump_interp[:, j] = v_int @ w_levy            # (Nx,)

    return jump_interp, lambda_nu_q


# ---------------------------------------------------------------------------
# Policy objective evaluation for argmin (vectorised over u)
# ---------------------------------------------------------------------------

def policy_objective_vectorized(
    V_curr: np.ndarray,
    V_next: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_grid: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    p,
    gp,
    A1: float,
) -> np.ndarray:
    """Compute the Hamiltonian objective for every (i, j, l) triple.

    Returns obj[i, j, l] = chi*u_l²/2 + L_local^{u_l}[V_curr]_{i,j}
                            + J^{u_l}[V_next]_{i,j}
    where J^u = jump_interp^u − λ_ν V_next (compensated jump term).
    (u-independent running-cost terms are omitted for argmin purposes).

    Parameters
    ----------
    V_curr  : (Nx, Ny) – current value function iterate V^{(k)}
    V_next  : (Nx, Ny) – value at the next time step V^{n+1}
    u_grid  : (Nu,)    – candidate control values
    ...

    Returns
    -------
    obj : (Nx, Ny, Nu)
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

    ky  = kappa * (vartheta - y_arr)    # (Ny,)
    kyp = np.maximum(ky, 0.0)
    kym = np.minimum(ky, 0.0)

    # y-direction is independent of u: precompute once
    # c_yp, c_ym shape (Ny,), broadcast to (Nx, Ny)
    c_yp = kyp / dy + sy2
    c_ym = (-kym) / dy + sy2

    # V_curr shifted in y (central diff for diagnostics; upwind used here)
    Vij   = V_curr                                       # (Nx, Ny)
    V_jp1 = np.roll(V_curr, -1, axis=1); V_jp1[:, -1] = V_curr[:, -1]
    V_jm1 = np.roll(V_curr,  1, axis=1); V_jm1[:,  0] = V_curr[:,  0]
    V_ip1 = np.roll(V_curr, -1, axis=0); V_ip1[-1, :] = V_curr[-1, :]
    V_im1 = np.roll(V_curr,  1, axis=0); V_im1[ 0, :] = V_curr[ 0, :]

    # y-direction local contribution (same for all u)
    L_y = (c_yp * V_jp1 + c_ym * V_jm1
           - (c_yp + c_ym)[:, np.newaxis].T.reshape(1, Ny) * Vij)
    # NOTE: broadcast correction
    L_y = (c_yp[np.newaxis, :] * V_jp1
           + c_ym[np.newaxis, :] * V_jm1
           - (c_yp + c_ym)[np.newaxis, :] * Vij)       # (Nx, Ny)

    # x diffusion (same for all u)
    L_xdiff = sx2 * (V_ip1 + V_im1 - 2.0 * Vij)       # (Nx, Ny)

    # sigma_I^2/2 * Vyy correction
    L_ydiff = sy2 * (V_jp1 + V_jm1 - 2.0 * Vij)       # (Nx, Ny)

    # Precompute per-control quantities
    h_grid   = np.exp(-gamma * u_grid)                  # (Nu,)
    exp_y    = np.exp(y_arr)                             # (Ny,)

    obj = np.empty((Nx, Ny, Nu), dtype=np.float64)

    for l, (u_l, h_l) in enumerate(zip(u_grid, h_grid)):
        # Effective x-drift beta_eff (Nx, Ny)
        tilde_ell = exp_y[np.newaxis, :] * h_l * A1    # (1, Ny)
        beta = r * x_arr[:, np.newaxis] + pi_0 - chi_v * u_l**2 / 2.0 + tilde_ell
        bp   = np.maximum(beta, 0.0)
        bm   = np.minimum(beta, 0.0)

        # Upwind x-drift contribution: L_xdrift = bp*(V_{i+1}-V_i)/dx + bm*(V_i-V_{i-1})/dx
        L_xdrift = (bp * (V_ip1 - Vij) + bm * (Vij - V_im1)) / dx

        # Total local operator value
        L_local = L_xdrift + L_xdiff + L_ydiff

        # Jump contribution: sum_k w_k V_interp(x_i - ell_{ij,k}, y_j) - lambda_nu * V_ij
        i_idx = np.arange(Nx, dtype=np.float64)
        j_out = np.zeros((Nx, Ny), dtype=np.float64)
        for j in range(Ny):
            exp_yj = float(exp_y[j])
            V_col  = V_next[:, j]
            delta  = exp_yj * z_nodes * h_l            # (Nz,)
            frac   = delta / dx                         # (Nz,)
            # (Nx, Nz) interpolation
            i_lo_f = i_idx[:, np.newaxis] - frac[np.newaxis, :]
            i_lo   = np.clip(np.floor(i_lo_f).astype(np.int32), 0, Nx-1)
            i_hi   = np.clip(i_lo + 1, 0, Nx-1)
            alpha  = np.clip(i_lo_f - np.floor(i_lo_f), 0.0, 1.0)
            v_int  = (1.0 - alpha) * V_col[i_lo] + alpha * V_col[i_hi]
            j_out[:, j] = v_int @ w_levy               # (Nx,)

        lambda_nu_q = float(np.sum(w_levy))
        J_u = j_out - lambda_nu_q * V_next             # (Nx, Ny)

        # Hamiltonian: chi*u²/2 + L_local + J_u  (all terms additive for argmin)
        # u-independent running-cost terms are omitted because they cancel in argmin.
        obj[:, :, l] = chi_v * u_l**2 / 2.0 + L_local + J_u

    return obj
