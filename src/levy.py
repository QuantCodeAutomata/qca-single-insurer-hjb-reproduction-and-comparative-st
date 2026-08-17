"""Tempered-Pareto Lévy measure and related jump-process computations.

The Lévy density (jump measure density) for the claim-size process is:

    ν(z) = λ_J · α · z_min^α · z^{-1-α} · exp(-τ_J · (z - z_min)),   z ≥ z_min

All quadrature over the mark space uses Gauss–Legendre nodes on
``[z_min, z_max]`` with ``Nz`` nodes.  The returned quadrature weights
already incorporate the GL integration weights *and* the Lévy density,
so that ``sum(weights) ≈ λ_ν`` (total jump intensity).
"""

from __future__ import annotations

import numpy as np

from params import ModelParams, GridParams


# ---------------------------------------------------------------------------
# Lévy density
# ---------------------------------------------------------------------------

def levy_density(z: np.ndarray, p: ModelParams) -> np.ndarray:
    """Evaluate the tempered-Pareto Lévy density ν(z).

    .. math::

        \\nu(z) = \\lambda_J \\, \\alpha \\, z_{\\min}^{\\alpha}
                  \\, z^{-1-\\alpha}
                  \\, e^{-\\tau_J (z - z_{\\min})},
        \\quad z \\ge z_{\\min}.

    Parameters
    ----------
    z : array_like
        Mark values at which to evaluate ν.  Should satisfy ``z ≥ z_min``.
    p : ModelParams
        Model parameters (uses ``lambda_J``, ``alpha``, ``z_min``,
        ``tau_J``).

    Returns
    -------
    ndarray, shape matching *z*
        Lévy density values, dtype float64.
    """
    z = np.asarray(z, dtype=np.float64)
    return (
        p.lambda_J
        * p.alpha
        * p.z_min ** p.alpha
        * z ** (-1.0 - p.alpha)
        * np.exp(-p.tau_J * (z - p.z_min))
    )


# ---------------------------------------------------------------------------
# Quadrature over the mark space
# ---------------------------------------------------------------------------

def build_jump_quadrature(p: ModelParams, gp: GridParams) -> tuple[np.ndarray, np.ndarray]:
    """Build Gauss–Legendre quadrature for integrals against the Lévy measure.

    Maps ``Nz`` Gauss–Legendre nodes from the canonical interval ``[-1, 1]``
    to ``[z_min, z_max]`` and pre-multiplies the integration weights by the
    Lévy density ν(z).  The result satisfies:

    .. math::

        \\sum_k w_k \\approx \\int_{z_{\\min}}^{z_{\\max}} \\nu(z)\\, dz
                            \\approx \\lambda_{\\nu}

    and, for any measurable ``f``:

    .. math::

        \\sum_k w_k \\, f(z_k) \\approx
        \\int_{z_{\\min}}^{z_{\\max}} f(z)\\, \\nu(z)\\, dz.

    Parameters
    ----------
    p  : ModelParams  – model parameters (``z_min``, ``lambda_J``, ``alpha``, ``tau_J``)
    gp : GridParams   – grid configuration (``Nz``, ``z_max``)

    Returns
    -------
    z_nodes : ndarray, shape ``(Nz,)``
        Quadrature nodes in ascending order, all in ``[z_min, z_max]``.
    weights : ndarray, shape ``(Nz,)``
        Positive quadrature weights (GL weight × Jacobian × ν(z_k)).
    """
    xi, w_gl = np.polynomial.legendre.leggauss(gp.Nz)   # nodes/weights on [-1,1]

    a, b = float(p.z_min), float(gp.z_max)
    jacobian = (b - a) / 2.0
    z_nodes = (b + a) / 2.0 + jacobian * xi              # map to [z_min, z_max]

    weights = w_gl * jacobian * levy_density(z_nodes, p)

    # Return in ascending z order for consistent downstream use
    order = np.argsort(z_nodes)
    return z_nodes[order].astype(np.float64), weights[order].astype(np.float64)


# ---------------------------------------------------------------------------
# Lévy-integral summary statistics
# ---------------------------------------------------------------------------

def compute_lambda_nu(z_nodes: np.ndarray, weights: np.ndarray) -> float:
    """Total jump intensity λ_ν = ∫ ν(z) dz ≈ Σ_k w_k.

    Parameters
    ----------
    z_nodes : ndarray  – quadrature nodes (not used directly; kept for API symmetry)
    weights : ndarray  – pre-multiplied quadrature weights from :func:`build_jump_quadrature`

    Returns
    -------
    float
        Approximate total Lévy intensity over the truncated support.
    """
    return float(np.sum(weights))


def compute_A_p(z_nodes: np.ndarray, weights: np.ndarray, p_order: int) -> float:
    """Compute the *p*-th Lévy moment A_p = ∫ z^p ν(z) dz.

    .. math::

        A_p = \\sum_k w_k \\, z_k^{p}

    Parameters
    ----------
    z_nodes : ndarray  – quadrature nodes from :func:`build_jump_quadrature`
    weights : ndarray  – corresponding pre-multiplied weights
    p_order : int      – moment order (e.g. 1, 2, 3)

    Returns
    -------
    float
        Approximation of the *p*-th Lévy moment.
    """
    return float(np.sum(weights * z_nodes ** p_order))


# ---------------------------------------------------------------------------
# Exponential-affine kernel and compensated functionals
# ---------------------------------------------------------------------------

def h_func(u: np.ndarray | float, gamma: float = 1.0) -> np.ndarray:
    """Exponential kernel h(u) = exp(-γ u) used in the claim-cost functional.

    Parameters
    ----------
    u     : array_like  – control values
    gamma : float       – risk-aversion coefficient (default 1.0)

    Returns
    -------
    ndarray
        h(u) values, dtype float64.
    """
    return np.exp(-gamma * np.asarray(u, dtype=np.float64))


def compute_tilde_ell(y: float, u: float, A1: float) -> float:
    """Compensated drift  ℓ̃(y, u) = exp(y) · h(u) · A_1.

    Represents the risk-adjusted expected claim outflow entering the
    HJB running cost.

    Parameters
    ----------
    y  : float  – current log-exposure level
    u  : float  – current control (retention fraction)
    A1 : float  – first Lévy moment A_1 = ∫ z ν(z) dz

    Returns
    -------
    float
    """
    return float(np.exp(y) * h_func(u) * A1)


def compute_Lambda_p(
    y: float,
    u: float,
    A_p_values: np.ndarray,
    gamma: float = 1.0,
) -> np.ndarray:
    """Evaluate the vector of functionals Λ_p(y, u) for p = 1, …, len(A_p_values).

    .. math::

        \\Lambda_p(y, u) = e^{p y} \\cdot h(u)^p \\cdot A_p,
        \\quad p = 1, 2, \\ldots

    where A_p are the Lévy moments and h(u) = exp(-γ u).

    Parameters
    ----------
    y          : float    – log-exposure state
    u          : float    – control value
    A_p_values : ndarray  – shape ``(P,)``; entry *i* is A_{i+1}
    gamma      : float    – risk-aversion coefficient (default 1.0)

    Returns
    -------
    ndarray, shape ``(P,)``
        Λ_p(y, u) for p = 1, …, P.
    """
    A_p = np.asarray(A_p_values, dtype=np.float64)
    p_orders = np.arange(1, len(A_p) + 1, dtype=np.float64)
    h = float(h_func(u, gamma))
    return np.exp(p_orders * y) * h ** p_orders * A_p


# ---------------------------------------------------------------------------
# Acceptance-rejection sampler for the conditional mark distribution
# ---------------------------------------------------------------------------

def sample_mark_ar(
    n_samples: int,
    p: ModelParams,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw i.i.d. jump marks from the tempered-Pareto conditional density.

    Uses acceptance-rejection with a Pareto(α, z_min) proposal:

    1. Draw  Z₀ = z_min · (1 − U)^{-1/α},  U ~ Uniform(0, 1).
    2. Accept with probability  exp(-τ_J · (Z₀ − z_min)).

    The acceptance rate equals the ratio of the tempered- to plain-Pareto
    integrated density and is strictly positive for finite τ_J.

    Parameters
    ----------
    n_samples : int
        Number of accepted samples to return.
    p : ModelParams
        Model parameters (uses ``alpha``, ``z_min``, ``tau_J``).
    rng : np.random.Generator, optional
        A seeded NumPy random generator.  If ``None``, uses
        ``np.random.default_rng()``.

    Returns
    -------
    ndarray, shape ``(n_samples,)``
        Accepted jump-mark samples, dtype float64.
    """
    if rng is None:
        rng = np.random.default_rng()

    alpha = float(p.alpha)
    z_min = float(p.z_min)
    tau_J = float(p.tau_J)

    accepted: list[np.ndarray] = []
    total_accepted = 0
    batch = max(n_samples * 4, 1024)   # over-sample to amortise overhead

    while total_accepted < n_samples:
        U = rng.uniform(0.0, 1.0, size=batch)
        Z0 = z_min * (1.0 - U) ** (-1.0 / alpha)           # Pareto proposal
        accept_prob = np.exp(-tau_J * (Z0 - z_min))
        V = rng.uniform(0.0, 1.0, size=batch)
        acc = Z0[V < accept_prob]
        if acc.size:
            accepted.append(acc)
            total_accepted += acc.size

    samples = np.concatenate(accepted)[:n_samples]
    return samples.astype(np.float64)


# ---------------------------------------------------------------------------
# Diagnostic: monotonicity of Λ_p in y
# ---------------------------------------------------------------------------

def verify_Lambda_p_monotone_y(
    y_vals: np.ndarray,
    u_fixed: float,
    A_p_vals: np.ndarray,
) -> bool:
    """Verify that Λ_p(y, u) is strictly increasing in y for p ∈ {1, 2, 3, 4}.

    Since Λ_p(y, u) = exp(p y) · h(u)^p · A_p and A_p > 0, h(u) > 0,
    the function is strictly increasing in y whenever A_p > 0.

    Parameters
    ----------
    y_vals  : array_like  – sorted (or unsorted) y values to check
    u_fixed : float       – fixed control value
    A_p_vals: ndarray     – shape at least ``(4,)``; first four Lévy moments

    Returns
    -------
    bool
        ``True`` if all four Λ_p are strictly increasing in y.

    Raises
    ------
    AssertionError
        If any Λ_p is non-monotone, with a descriptive message.
    """
    y = np.sort(np.asarray(y_vals, dtype=np.float64))
    A_p = np.asarray(A_p_vals, dtype=np.float64)

    for idx, p_ord in enumerate([1, 2, 3, 4]):
        lp = np.array([compute_Lambda_p(yv, u_fixed, A_p)[idx] for yv in y])
        if not np.all(np.diff(lp) > 0):
            raise AssertionError(
                f"Λ_{p_ord}(y, u_fixed={u_fixed}) is not strictly increasing in y. "
                f"Differences: {np.diff(lp)}"
            )

    return True


def gauss_legendre_nodes_weights(
    n: int,
    a: float = 0.05,
    b: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre quadrature nodes and weights on the interval [a, b].

    Returns *n* nodes and weights scaled so that:

        sum_k w_k f(z_k)  ≈  integral_a^b f(z) dz

    Parameters
    ----------
    n : int   – number of quadrature nodes.
    a : float – lower integration limit.
    b : float – upper integration limit.

    Returns
    -------
    nodes   : ndarray (n,)
    weights : ndarray (n,)  – all positive.
    """
    nodes_ref, weights_ref = np.polynomial.legendre.leggauss(n)
    # Map from [-1, 1] to [a, b]
    nodes   = 0.5 * (b - a) * nodes_ref + 0.5 * (b + a)
    weights = 0.5 * (b - a) * weights_ref
    return nodes, weights


def compute_jump_quadrature(
    p: ModelParams,
    n: int = 200,
    z_max: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Gauss–Legendre nodes and weights weighted by the Lévy density.

    The resulting quadrature approximates integrals against the Lévy measure:

        integral_{z_min}^{z_max} f(z) nu(dz)
        ≈ sum_k w_k^nu f(z_k)

    where ``w_k^nu = w_k_GL * levy_density(z_k)``.

    Parameters
    ----------
    p     : ModelParams – provides ``z_min``, ``tau_J``, ``lambda_J``, ``alpha``.
    n     : int         – number of quadrature nodes.
    z_max : float       – upper truncation of the Lévy support.

    Returns
    -------
    z_nodes  : ndarray (n,)
    w_levy   : ndarray (n,)  – positive quadrature weights for the Lévy measure.
    """
    z_min = float(p.z_min)
    z_nodes, w_gl = gauss_legendre_nodes_weights(n, a=z_min, b=z_max)
    nu_vals = levy_density(z_nodes, p)
    w_levy  = w_gl * nu_vals
    return z_nodes, w_levy
