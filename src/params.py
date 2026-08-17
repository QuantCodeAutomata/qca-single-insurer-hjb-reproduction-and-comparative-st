"""Calibration parameters for the catastrophe insurer HJB/MFG problem.

Hierarchy
---------
BaselineParams  – Table 1 baseline (Section 6)
BenchmarkParams – Section 7.3 adjusted benchmark (overrides four fields)
MFGParams       – extends BenchmarkParams with mean-field coupling coefficients
GridParams      – numerical grid configuration (three named presets)
"""

from __future__ import annotations

import dataclasses
from typing import Union


# ---------------------------------------------------------------------------
# Model parameter dataclasses
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class BaselineParams:
    """Table 1 baseline calibration parameters.

    Time / horizon
    --------------
    T        : float  – planning horizon [years]
    vartheta : float  – time-preference / discounting inside the running cost

    Loss process
    ------------
    kappa    : float  – mean-reversion speed of the log-loss exposure Y
    sigma_I  : float  – diffusion coefficient of Y

    Claim severity (tempered Pareto)
    ---------------------------------
    alpha    : float  – tail-index of the Pareto kernel
    lambda_J : float  – jump-rate scale (overall Lévy intensity scale)
    z_min    : float  – lower support of jump marks [fraction of insured value]
    tau_J    : float  – tempering exponent (exponential tilt)

    Financial / market
    ------------------
    r        : float  – risk-free interest rate
    pi_0     : float  – equity risk-premium
    sigma_X  : float  – volatility of the investment portfolio (X process)

    Preferences / costs
    -------------------
    gamma    : float  – risk-aversion coefficient
    chi      : float  – proportional reinsurance loading (cost factor)
    delta    : float  – surplus dividend / force-of-interest term

    Solvency / regulatory
    ----------------------
    x_crit   : float  – critical surplus threshold triggering ruin cost

    Penalty / reward scalings
    -------------------------
    omega    : float  – ruin-penalty multiplier
    zeta     : float  – bequest / terminal reward scaling
    m_pen    : int    – exponent in ruin-penalty polynomial
    q_sol   : int    – exponent in solvency-region reward
    p_star   : int    – truncation order for Lambda_p expansion
    """

    # Horizon
    T: float = 5.0
    vartheta: float = 0.0

    # Loss process
    kappa: float = 7.07
    sigma_I: float = 0.20

    # Claim severity
    alpha: float = 1.71
    lambda_J: float = 0.20
    z_min: float = 0.01
    tau_J: float = 0.10

    # Financial
    r: float = 0.03
    pi_0: float = 0.08
    sigma_X: float = 0.10

    # Preferences
    gamma: float = 1.00
    chi: float = 0.20
    delta: float = 0.03

    # Solvency
    x_crit: float = 0.50

    # Penalties / rewards
    omega: float = 2.00
    zeta: float = 0.50
    m_pen: int = 2
    q_sol: int = 2
    p_star: int = 3


@dataclasses.dataclass
class BenchmarkParams(BaselineParams):
    """Section 7.3 adjusted benchmark.

    Differs from :class:`BaselineParams` in four fields::

        chi      : 0.20 → 0.04   (cheaper reinsurance)
        lambda_J : 0.20 → 0.30   (higher jump frequency)
        z_min    : 0.01 → 0.05   (larger minimum claim size)
        omega    : 2.00 → 4.00   (heavier ruin penalty)

    All remaining parameters are inherited unchanged from
    :class:`BaselineParams`.
    """

    chi: float = 0.04
    lambda_J: float = 0.30
    z_min: float = 0.05
    omega: float = 4.0


@dataclasses.dataclass
class MFGParams(BenchmarkParams):
    """Mean-field game extension of :class:`BenchmarkParams`.

    Adds two mean-field coupling coefficients:

    gamma_D : float – demand-side coupling strength (how the aggregate
                      reinsurance demand affects individual premia)
    gamma_S : float – supply-side coupling strength (capacity feedback)
    """

    gamma_D: float = 0.25
    gamma_S: float = 0.50


# ---------------------------------------------------------------------------
# Grid configuration dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GridParams:
    """Numerical grid configuration for the HJB finite-difference solver.

    Attributes
    ----------
    Nt   : int   – number of time steps (time grid has Nt+1 nodes)
    Nx   : int   – number of surplus (x) grid nodes
    Ny   : int   – number of log-exposure (y) grid nodes
    Nu   : int   – number of control (u) grid nodes (control grid has Nu+1 nodes)
    Nz   : int   – number of Gauss–Legendre quadrature nodes for the Lévy integral
    z_max: float – upper truncation of the jump-mark support for quadrature
    dx   : float – surplus grid spacing (computed by make_grid)
    dy   : float – log-exposure grid spacing (computed by make_grid)
    dt   : float – time step (computed by make_grid)
    du   : float – control grid spacing (computed by make_grid)
    """

    Nt: int
    Nx: int
    Ny: int
    Nu: int
    Nz: int
    z_max: float = 20.0
    dx: float = 0.0
    dy: float = 0.0
    dt: float = 0.0
    du: float = 0.0

    # ------------------------------------------------------------------
    # Named presets
    # ------------------------------------------------------------------

    @classmethod
    def fast(cls) -> GridParams:
        """Coarse grid for rapid prototyping (Nt=50, Nx=50, Ny=25, Nu=20, Nz=50)."""
        return cls(Nt=50, Nx=50, Ny=25, Nu=20, Nz=50, z_max=20.0)

    @classmethod
    def medium(cls) -> GridParams:
        """Intermediate grid for production runs (Nt=200, Nx=200, Ny=75, Nu=50, Nz=100)."""
        return cls(Nt=200, Nx=200, Ny=75, Nu=50, Nz=100, z_max=20.0)

    @classmethod
    def paper(cls) -> GridParams:
        """High-resolution grid matching paper figures (Nt=500, Nx=400, Ny=150, Nu=100, Nz=200)."""
        return cls(Nt=500, Nx=400, Ny=150, Nu=100, Nz=200, z_max=20.0)


# ---------------------------------------------------------------------------
# Convenience type alias used in grids.py and levy.py
# ---------------------------------------------------------------------------

ModelParams = Union[BaselineParams, BenchmarkParams, MFGParams]


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def get_grid_params(mode: str = "MEDIUM") -> GridParams:
    """Return a :class:`GridParams` instance for the requested resolution preset.

    Parameters
    ----------
    mode : {"FAST", "MEDIUM", "PAPER"}
        Case-insensitive resolution preset.

    Returns
    -------
    GridParams
        Grid configuration for the chosen preset.

    Raises
    ------
    ValueError
        If *mode* is not one of the recognised preset names.
    """
    presets = {
        "FAST":   GridParams.fast,
        "COARSE": GridParams.fast,    # alias
        "MEDIUM": GridParams.medium,
        "PAPER":  GridParams.paper,
        "FINE":   GridParams.paper,   # alias
    }
    key = mode.upper()
    if key not in presets:
        raise ValueError(
            f"Unknown grid mode {mode!r}. Choose from: {list(presets)}."
        )
    return presets[key]()


def table1_baseline() -> BaselineParams:
    """Return the original Table 1 baseline calibration parameters."""
    return BaselineParams()


def adjusted_benchmark(**overrides) -> BenchmarkParams:
    """Return Section 7.3 adjusted benchmark, with optional overrides.

    Parameters
    ----------
    **overrides
        Any ``BenchmarkParams`` field to override.
    """
    base = BenchmarkParams()
    if overrides:
        import dataclasses as _dc
        return _dc.replace(base, **overrides)
    return base


def make_benchmark_params(**overrides) -> BenchmarkParams:
    """Create a :class:`BenchmarkParams` instance with optional field overrides.

    Useful for parameter sweeps around the Section 7.3 benchmark.

    Parameters
    ----------
    **overrides
        Keyword arguments matching field names of :class:`BenchmarkParams`.
        Any unrecognised key raises a :class:`TypeError`.

    Returns
    -------
    BenchmarkParams
        A new instance with the requested fields replaced.

    Examples
    --------
    >>> p = make_benchmark_params(lambda_J=0.50, omega=6.0)
    >>> p.lambda_J
    0.5
    >>> p.chi  # unchanged from benchmark default
    0.04
    """
    base = BenchmarkParams()
    return dataclasses.replace(base, **overrides)
