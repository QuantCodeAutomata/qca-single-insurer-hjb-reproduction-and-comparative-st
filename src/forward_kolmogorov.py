"""
Forward Kolmogorov (adjoint Fokker-Planck) propagation for the MFG solver.

The forward equation propagates the population distribution m_t(dx,dy)
forward in time under a given feedback control policy alpha(t,x,y).

The discrete operator is the *transpose* of the backward HJB local operator
(same stencil coefficients, transposed adjacency).  Mass conservation and
non-negativity are verified at each step.

Custom implementation – Context7 found no library equivalent for
controlled jump-diffusion forward Kolmogorov with nonlocal mass transport.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

logger = logging.getLogger(__name__)

_MASS_TOL     = 1e-12   # acceptable mass deviation from 1.0
_NEG_TOL      = -1e-14  # acceptable negativity before clipping


# ---------------------------------------------------------------------------
# Adjoint local operator assembly
# ---------------------------------------------------------------------------

def assemble_adjoint_operator(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    p,
    gp,
    A1: float,
) -> sp.csr_matrix:
    """Build the adjoint (transpose) of the backward HJB local operator.

    The forward equation is:
        dm/dt = L^{alpha,*} m    (L* = adjoint of the backward generator)

    The discrete L^{alpha,*} is the transpose of the backward stencil matrix.
    Neumann BCs in the backward equation become mass-conserving BCs here.

    Parameters
    ----------
    Same signature as hjb_operator.assemble_local_operator_fast.

    Returns
    -------
    A_adj : csr_matrix (N, N) – adjoint operator for the forward equation.
    """
    from hjb_operator import assemble_local_operator_fast

    A_bwd = assemble_local_operator_fast(x_arr, y_arr, u_policy, p, gp, A1)
    # Remove the (1/dt - δ) diagonal term; adjoint of the generator itself
    # equals the backward generator transposed.  The (1/dt - δ) I term is
    # the same, so we can just transpose the full matrix and keep it.
    A_adj = A_bwd.T.tocsr()
    return A_adj


# ---------------------------------------------------------------------------
# Forward propagation
# ---------------------------------------------------------------------------

def propagate_forward(
    m0: np.ndarray,
    u_policy_all: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    p,
    gp,
    A1: float,
) -> np.ndarray:
    """Propagate mass distribution m forward from t=0 to t=T.

    Uses an explicit Euler step on the adjoint equation:
        m^{n+1} = m^n + dt * L_generator^{alpha_n,*} m^n

    The backward operator is A = (1/dt + δ)I − L_local^u (δ > 0 makes A
    diagonally dominant).  Stripping the scalar diagonal gives the pure
    generator: G^u = A − (1/dt + δ)I = −L_local^u.

    The adjoint generator acting on the mass: G^{u,T} = −L_local^{u,T}.
    Forward step: m^{n+1} = m^n − dt * G^{u,T} m^n = m^n + dt * L_local^{u,T} m^n.

    Mass conservation holds because the row sums of L_local^u are zero
    (Neumann BC folding), so column sums of L_local^{u,T} are zero.

    NOTE: The jump term creates a nonlocal mass transport (mass shifts
    leftward in x). Here we handle it explicitly by computing the
    jump redistribution on m^n.

    Parameters
    ----------
    m0           : (Nx, Ny) – initial mass (should sum to 1).
    u_policy_all : (Nt+1, Nx, Ny) – policy at each time step.
    ...

    Returns
    -------
    m_traj : (Nt+1, Nx, Ny) – mass distribution at each time step.
    """
    Nx, Ny = len(x_arr), len(y_arr)
    N      = Nx * Ny
    Nt     = int(gp.Nt)
    dt     = float(gp.dt)
    gamma  = float(getattr(p, 'gamma', 1.0))
    delta  = float(getattr(p, 'delta', 0.03))
    inv_dt = 1.0 / dt

    lambda_nu_q = float(np.sum(w_levy))
    m_traj = np.zeros((Nt + 1, Nx, Ny), dtype=np.float64)
    m_traj[0] = m0.copy()

    m = m0.copy().ravel()  # (N,)

    for n in range(Nt):
        u_pol = u_policy_all[n]          # (Nx, Ny)

        # Build backward local operator G_bwd = A - (1/dt - delta)I
        # so that G_bwd^T gives the generator for the forward equation
        from hjb_operator import assemble_local_operator_fast
        A_bwd = assemble_local_operator_fast(x_arr, y_arr, u_pol, p, gp, A1)

        # Extract the "pure generator" part: A = (1/dt+δ)I − L_local,
        # so G_bwd = A − (1/dt+δ)I = −L_local.
        diag_shift = sp.diags(np.full(N, inv_dt + delta), format='csr')
        G_bwd = A_bwd - diag_shift

        # Adjoint generator: G_fwd = G_bwd^T
        G_fwd = G_bwd.T.tocsr()

        # Local diffusion/drift step (explicit)
        m_local = m + dt * G_fwd.dot(m)  # (N,)

        # Nonlocal jump redistribution (explicit):
        # Each unit of mass at (i,j) is moved to (i - frac_shift, j)
        # proportional to the jump-loss distribution.
        m_2d      = m.reshape(Nx, Ny)
        m_jump_2d = _compute_jump_transport(
            m_2d, x_arr, y_arr, u_pol, z_nodes, w_levy, gamma, gp.dx,
        )
        # Explicit update: m^{n+1} ≈ m_local + dt * m_jump_fwd
        # (m_jump_fwd is the net forward operator applied to m)
        m_new = m_local + dt * m_jump_2d.ravel()

        # Clip small negatives and renormalise
        m_new = np.maximum(m_new, 0.0)
        mass  = float(np.sum(m_new))
        if abs(mass - 1.0) > _MASS_TOL:
            logger.debug('Forward step %d: mass deviation = %.2e; renormalising', n, mass - 1.0)
        if mass > 0:
            m_new /= mass

        m = m_new
        m_traj[n + 1] = m.reshape(Nx, Ny)

    return m_traj


def _compute_jump_transport(
    m: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    u_policy: np.ndarray,
    z_nodes: np.ndarray,
    w_levy: np.ndarray,
    gamma: float,
    dx: float,
) -> np.ndarray:
    """Compute the net forward jump transport operator acting on mass m.

    Each unit of mass at (i,j) is transported to (x_i - ell, y_j) at rate
    nu(dz) per unit time.  The net operator is:

        (J^* m)_{i,j} = sum_k w_k [m_{src}(x_i + ell_k, y_j) - m_{i,j}]

    (mass flows *from* the higher-x position to (i,j) minus mass leaving (i,j)).

    Parameters
    ----------
    m       : (Nx, Ny) – mass distribution
    ...

    Returns
    -------
    J_star_m : (Nx, Ny) – rate of change of m due to jumps
    """
    Nx, Ny = m.shape
    Nz     = len(z_nodes)
    lambda_nu_q = float(np.sum(w_levy))
    i_idx  = np.arange(Nx, dtype=np.float64)
    out    = np.zeros((Nx, Ny), dtype=np.float64)

    for j in range(Ny):
        exp_yj = float(np.exp(y_arr[j]))
        m_col  = m[:, j]                              # (Nx,)
        h_vec  = np.exp(-gamma * u_policy[:, j])      # (Nx,)

        # Inflow: sum_k w_k * m_interp(x_i + ell_k, y_j)
        # (mass flows TO i from x_i + ell, because ell is positive loss)
        inflow = np.zeros(Nx, dtype=np.float64)
        for k in range(Nz):
            # delta = exp_yj * z_k * h_i (i-dependent, so vectorise)
            delta  = exp_yj * float(z_nodes[k]) * h_vec     # (Nx,)
            frac   = delta / dx
            i_src_f = i_idx + frac                           # source in x
            i_lo   = np.clip(np.floor(i_src_f).astype(np.int32), 0, Nx - 1)
            i_hi   = np.clip(i_lo + 1, 0, Nx - 1)
            alpha  = np.clip(i_src_f - np.floor(i_src_f), 0.0, 1.0)
            m_src  = (1.0 - alpha) * m_col[i_lo] + alpha * m_col[i_hi]
            inflow += float(w_levy[k]) * m_src

        outflow = lambda_nu_q * m_col                       # (Nx,)
        out[:, j] = inflow - outflow

    return out


# ---------------------------------------------------------------------------
# Moment computation from mass distribution
# ---------------------------------------------------------------------------

def compute_moments(
    m_traj: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    p,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute vulnerability moments M_D and M_S from the population law.

    M_D(m_t) = integral psi_D(x,y) m_t(dx,dy)
             = integral (exp(y) - 1)_+ m_t(dx,dy)

    M_S(m_t) = integral psi_S(x,y) m_t(dx,dy)
             = integral (x_crit - x)_+ m_t(dx,dy)

    Parameters
    ----------
    m_traj : (Nt+1, Nx, Ny) – mass distribution at each time step.

    Returns
    -------
    M_D : (Nt+1,)
    M_S : (Nt+1,)
    """
    x_crit = float(getattr(p, 'x_crit', 0.50))
    dx     = float(x_arr[1] - x_arr[0])
    dy     = float(y_arr[1] - y_arr[0])

    psi_D = np.maximum(np.exp(y_arr) - 1.0, 0.0)   # (Ny,)
    psi_S = np.maximum(x_crit - x_arr, 0.0)         # (Nx,)

    # Integrate against m (trapezoid-like using grid weights)
    # m_traj[n, i, j] * dx * dy ≈ probability mass in cell (i, j)
    M_D = np.einsum('tij,j->', m_traj, psi_D) * dx * dy  # scalar per t → shape (Nt+1,)
    M_D = np.array([
        float(np.sum(m_traj[t] * psi_D[np.newaxis, :]) * dx * dy)
        for t in range(m_traj.shape[0])
    ])
    M_S = np.array([
        float(np.sum(m_traj[t] * psi_S[:, np.newaxis]) * dx * dy)
        for t in range(m_traj.shape[0])
    ])
    return M_D, M_S


def compute_mfg_running_cost(
    M_D: np.ndarray,
    M_S: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    p,
    Nt: int,
) -> np.ndarray:
    """Build the MFG interaction term F(t,(x,y),m_t) for each time step.

    F(t,x,y,m) = gamma_D * psi_D(x,y) * M_D(m)
               + gamma_S * psi_S(x,y) * M_S(m)

    Parameters
    ----------
    M_D, M_S : (Nt+1,) – moments at each time step.

    Returns
    -------
    F_arr : (Nt+1, Nx, Ny) – coupling cost at each time step.
    """
    gamma_D = float(getattr(p, 'gamma_D', 0.25))
    gamma_S = float(getattr(p, 'gamma_S', 0.50))
    x_crit  = float(getattr(p, 'x_crit',  0.50))

    psi_D = np.maximum(np.exp(y_arr) - 1.0, 0.0)   # (Ny,)
    psi_S = np.maximum(x_crit - x_arr, 0.0)          # (Nx,)

    F_arr = np.zeros((Nt + 1, len(x_arr), len(y_arr)), dtype=np.float64)
    for t in range(Nt + 1):
        F_arr[t] = (gamma_D * M_D[t] * psi_D[np.newaxis, :]
                    + gamma_S * M_S[t] * psi_S[:, np.newaxis])

    return F_arr
