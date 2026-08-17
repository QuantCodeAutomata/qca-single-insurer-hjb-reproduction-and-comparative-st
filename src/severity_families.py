"""Claim-severity distribution families for the catastrophe insurer model.

All families implement the :class:`SeverityFamily` abstract interface and
are parameterised so that the total jump intensity λ_ν is preserved across
families.  This allows fair comparison of solver output under different
distributional assumptions while keeping the aggregate arrival rate fixed.

The ``quadrature_weights(z_nodes)`` method returns the *density* of the
effective Lévy measure evaluated at ``z_nodes``.  Denoting the returned
array ``ρ(z)``, numerical integration via the trapezoidal rule satisfies:

.. math::

    \\int_{z_{\\min}}^{z_{\\max}} \\rho(z)\\, dz \\approx \\lambda_{\\nu}

so that ``sum(family.quadrature_weights(z_nodes) * dz) ≈ λ_ν`` for any
uniform or fine-enough quadrature grid.

Implemented families
--------------------
:class:`TemperedParetoFamily`  – full tempered-Pareto Lévy measure (baseline)
:class:`LognormalFamily`       – lognormal with matched 95th percentile
:class:`WeibullFamily`         – Weibull with matched 95th percentile
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import integrate, interpolate, optimize, stats


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class SeverityFamily(ABC):
    """Abstract interface for claim-severity distribution families.

    Every concrete subclass must implement the five abstract methods below.
    The concrete ``compute_moments`` method is provided here and can be used
    directly without overriding.
    """

    @abstractmethod
    def pdf(self, z: np.ndarray) -> np.ndarray:
        """Conditional PDF of the mark distribution, f(z).

        Parameters
        ----------
        z : array_like
            Mark values (must be within the support).

        Returns
        -------
        ndarray
            PDF values, same shape as *z*.
        """

    @abstractmethod
    def cdf(self, z: np.ndarray) -> np.ndarray:
        """Conditional CDF of the mark distribution, F(z).

        Parameters
        ----------
        z : array_like
            Mark values.

        Returns
        -------
        ndarray
            CDF values in ``[0, 1]``, same shape as *z*.
        """

    @abstractmethod
    def ppf(self, q: float) -> float:
        """Percent-point function (quantile), F^{-1}(q).

        Parameters
        ----------
        q : float
            Probability in ``(0, 1)``.

        Returns
        -------
        float
            Quantile value.
        """

    @abstractmethod
    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw i.i.d. samples from the conditional mark distribution.

        Parameters
        ----------
        size : int
            Number of samples.
        rng : np.random.Generator
            Seeded NumPy random generator.

        Returns
        -------
        ndarray, shape ``(size,)``
        """

    @abstractmethod
    def quadrature_weights(self, z_nodes: np.ndarray) -> np.ndarray:
        """Effective Lévy density evaluated at *z_nodes*.

        The returned values ``ρ(z_nodes)`` satisfy:

        .. math::

            \\int \\rho(z)\\, dz \\approx \\lambda_{\\nu}

        so that their trapezoid-rule integral over the domain ≈ λ_ν.
        For the :class:`TemperedParetoFamily` this is the raw Lévy density
        ν(z).  For calibration-matched families it is λ_ν · f(z).

        Parameters
        ----------
        z_nodes : array_like
            Evaluation points (within the support).

        Returns
        -------
        ndarray, same shape as *z_nodes*
        """

    def compute_moments(self, p_list: list[int], z_nodes: np.ndarray) -> dict[int, float]:
        """Numerically compute Lévy-measure moments via the trapezoidal rule.

        .. math::

            \\hat{A}_p = \\int_{z_{\\min}}^{z_{\\max}}
                         z^p \\, \\rho(z) \\, dz
                       \\approx \\sum_k \\rho(z_k) \\, z_k^p \\, \\Delta z_k

        where ρ(z) = ``quadrature_weights(z)`` and the integral is
        approximated with ``np.trapz``.

        Parameters
        ----------
        p_list  : list of int
            Moment orders to compute.
        z_nodes : array_like
            Evaluation grid (sorted ascending, within support).

        Returns
        -------
        dict[int, float]
            Mapping ``p → Â_p`` for each *p* in *p_list*.
        """
        z = np.sort(np.asarray(z_nodes, dtype=np.float64))
        dens = self.quadrature_weights(z)
        return {p: float(np.trapz(dens * z ** p, z)) for p in p_list}


# ---------------------------------------------------------------------------
# Concrete family 1: Tempered Pareto (baseline)
# ---------------------------------------------------------------------------

class TemperedParetoFamily(SeverityFamily):
    """Full tempered-Pareto Lévy measure (baseline family).

    The Lévy density is:

    .. math::

        \\nu(z) = \\lambda_J \\, \\alpha \\, z_{\\min}^{\\alpha}
                  \\, z^{-1-\\alpha}
                  \\, e^{-\\tau_J (z - z_{\\min})},
        \\quad z \\ge z_{\\min}.

    The conditional mark density (given a jump) is f(z) = ν(z) / λ_ν
    where λ_ν = ∫ ν(z) dz.

    Parameters
    ----------
    alpha     : float – Pareto tail index α > 1
    z_min     : float – lower support of the mark distribution
    tau_J     : float – exponential tempering rate τ_J ≥ 0
    lambda_nu : float – Lévy intensity scale (= λ_J in the model parameters)

    Notes
    -----
    *  The total intensity (= ``compute_lambda_nu`` from ``levy.py``) equals
       ``lambda_nu * I`` where ``I ≤ 1`` is the tempering factor; it equals
       ``lambda_nu`` exactly when ``tau_J = 0`` (pure Pareto).
    *  A CDF interpolation table is built at initialisation for fast
       ``cdf`` and ``ppf`` evaluation.
    """

    def __init__(
        self,
        alpha: float,
        z_min: float,
        tau_J: float,
        lambda_nu: float,
    ) -> None:
        self.alpha = float(alpha)
        self.z_min = float(z_min)
        self.tau_J = float(tau_J)
        self.lambda_nu = float(lambda_nu)   # plays the role of λ_J

        # --- total mass: ∫_{z_min}^{∞} ν(z) dz  (= λ_J · I, I ≤ 1) ---
        self._total_mass, _ = integrate.quad(
            self._raw_density_scalar,
            self.z_min,
            np.inf,
            limit=300,
            epsabs=1e-12,
            epsrel=1e-12,
        )

        # --- build CDF interpolation table on a log-spaced grid ---
        z_lo = self.z_min
        z_hi = max(self.z_min * 1e5, 1e4)          # safely past any quantile
        z_fine = np.logspace(
            np.log10(z_lo), np.log10(z_hi), 30_000
        )
        dens_fine = self._raw_density_scalar(z_fine)
        cum = np.concatenate(
            [[0.0], integrate.cumulative_trapezoid(dens_fine, z_fine)]
        )
        # Normalise to get F(z)
        cdf_fine = cum / self._total_mass
        cdf_fine = np.clip(cdf_fine, 0.0, 1.0)

        self._cdf_interp = interpolate.interp1d(
            z_fine, cdf_fine,
            kind="linear", bounds_error=False,
            fill_value=(0.0, 1.0),
        )
        self._ppf_interp = interpolate.interp1d(
            cdf_fine, z_fine,
            kind="linear", bounds_error=False,
            fill_value=(z_lo, z_hi),
        )

    # ------------------------------------------------------------------
    def _raw_density_scalar(self, z: np.ndarray) -> np.ndarray:
        """Lévy density ν(z) (unnormalised, vectorised)."""
        z = np.asarray(z, dtype=np.float64)
        return (
            self.lambda_nu
            * self.alpha
            * self.z_min ** self.alpha
            * z ** (-1.0 - self.alpha)
            * np.exp(-self.tau_J * (z - self.z_min))
        )

    # ------------------------------------------------------------------
    def pdf(self, z: np.ndarray) -> np.ndarray:
        """Conditional mark PDF f(z) = ν(z) / λ_ν."""
        z = np.asarray(z, dtype=np.float64)
        result = np.zeros_like(z)
        mask = z >= self.z_min
        result[mask] = self._raw_density_scalar(z[mask]) / self._total_mass
        return result

    def cdf(self, z: np.ndarray) -> np.ndarray:
        """Conditional mark CDF F(z) via the precomputed interpolation table."""
        z = np.asarray(z, dtype=np.float64)
        return np.clip(self._cdf_interp(z), 0.0, 1.0)

    def ppf(self, q: float) -> float:
        """Quantile F^{-1}(q) via the precomputed inverse interpolation table."""
        return float(self._ppf_interp(float(q)))

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Acceptance-rejection sampler with Pareto(α, z_min) proposal.

        Proposal: Z₀ = z_min · (1 − U)^{-1/α}, U ~ Uniform(0, 1).
        Accept with probability exp(−τ_J · (Z₀ − z_min)).
        """
        accepted: list[np.ndarray] = []
        total = 0
        batch = max(size * 4, 1024)
        while total < size:
            U = rng.uniform(0.0, 1.0, batch)
            Z0 = self.z_min * (1.0 - U) ** (-1.0 / self.alpha)
            V = rng.uniform(0.0, 1.0, batch)
            acc = Z0[V < np.exp(-self.tau_J * (Z0 - self.z_min))]
            if acc.size:
                accepted.append(acc)
                total += acc.size
        return np.concatenate(accepted)[:size].astype(np.float64)

    def quadrature_weights(self, z_nodes: np.ndarray) -> np.ndarray:
        """Lévy density ν(z_nodes) = λ_J · α · z_min^α · z^{-1-α} · e^{-τ_J(z-z_min)}."""
        return self._raw_density_scalar(np.asarray(z_nodes, dtype=np.float64))


# ---------------------------------------------------------------------------
# Concrete family 2: Lognormal
# ---------------------------------------------------------------------------

class LognormalFamily(SeverityFamily):
    """Lognormal claim-size family calibrated to match the baseline 95th percentile.

    The lognormal location parameter μ is solved from:

    .. math::

        q_{95} = e^{\\mu + \\sigma_{\\ln} \\Phi^{-1}(0.95)}
        \\;\\Longrightarrow\\;
        \\mu = \\log(q_{95}) - \\sigma_{\\ln} \\Phi^{-1}(0.95).

    The effective Lévy density used for quadrature is λ_ν · f(z), where
    f is the lognormal PDF and λ_ν is the baseline total jump intensity.
    This preserves the total jump rate under fair comparison.

    Parameters
    ----------
    sigma_ln   : float – lognormal shape parameter σ_ln > 0
    q95_target : float – target 95th percentile (matched to baseline)
    lambda_nu  : float – baseline total jump intensity (fixed for fair comparison)
    """

    def __init__(
        self,
        sigma_ln: float,
        q95_target: float,
        lambda_nu: float,
    ) -> None:
        self.sigma_ln = float(sigma_ln)
        self.q95_target = float(q95_target)
        self.lambda_nu = float(lambda_nu)

        # Solve for μ from the 95th-percentile condition
        self.mu = np.log(q95_target) - sigma_ln * stats.norm.ppf(0.95)

        # scipy lognorm: shape s = sigma_ln, scale = exp(mu)
        self._dist = stats.lognorm(s=self.sigma_ln, scale=np.exp(self.mu))

    # ------------------------------------------------------------------
    def pdf(self, z: np.ndarray) -> np.ndarray:
        """Lognormal PDF f(z; μ, σ_ln)."""
        return self._dist.pdf(np.asarray(z, dtype=np.float64))

    def cdf(self, z: np.ndarray) -> np.ndarray:
        """Lognormal CDF F(z; μ, σ_ln)."""
        return self._dist.cdf(np.asarray(z, dtype=np.float64))

    def ppf(self, q: float) -> float:
        """Lognormal quantile F^{-1}(q; μ, σ_ln)."""
        return float(self._dist.ppf(float(q)))

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw lognormal samples via ``rng.lognormal``."""
        return rng.lognormal(mean=self.mu, sigma=self.sigma_ln, size=size).astype(
            np.float64
        )

    def quadrature_weights(self, z_nodes: np.ndarray) -> np.ndarray:
        """Effective Lévy density ρ(z) normalised to the quadrature domain.

        Returns ``λ_ν · f(z) / C`` where
        ``C = F(z_nodes.max()) − F(z_nodes.min())`` is the CDF mass over
        the provided node range.  This ensures

        .. math::

            \\int_{z_{\\min}}^{z_{\\max}} \\rho(z)\\, dz = \\lambda_{\\nu}

        for any quadrature domain ``[z_nodes.min(), z_nodes.max()]``,
        enabling fair comparison with the baseline tempered-Pareto family
        regardless of where z_min sits relative to the lognormal's support.
        """
        z = np.asarray(z_nodes, dtype=np.float64)
        norm = self._dist.cdf(float(z.max())) - self._dist.cdf(float(z.min()))
        if norm <= 0.0:
            norm = 1.0   # fallback: avoids division by zero on degenerate input
        return self.lambda_nu * self._dist.pdf(z) / norm


# ---------------------------------------------------------------------------
# Concrete family 3: Weibull
# ---------------------------------------------------------------------------

class WeibullFamily(SeverityFamily):
    """Weibull claim-size family calibrated to match the baseline 95th percentile.

    The scale parameter λ_w is determined from the target 95th percentile:

    .. math::

        q_{95} = \\lambda_w \\bigl(-\\ln(0.05)\\bigr)^{1/k}
        \\;\\Longrightarrow\\;
        \\lambda_w = \\frac{q_{95}}{(-\\ln(0.05))^{1/k}}.

    CDF and PDF:

    .. math::

        F(z) = 1 - e^{-(z / \\lambda_w)^k},
        \\quad
        f(z) = \\frac{k}{\\lambda_w}
               \\Bigl(\\frac{z}{\\lambda_w}\\Bigr)^{k-1}
               e^{-(z / \\lambda_w)^k}.

    Parameters
    ----------
    k          : float – Weibull shape parameter k > 0
    q95_target : float – target 95th percentile (matched to baseline)
    lambda_nu  : float – baseline total jump intensity (fixed for fair comparison)
    """

    def __init__(
        self,
        k: float,
        q95_target: float,
        lambda_nu: float,
    ) -> None:
        self.k = float(k)
        self.q95_target = float(q95_target)
        self.lambda_nu = float(lambda_nu)

        # Solve for scale λ_w
        self.lambda_w = float(q95_target) / (-np.log(0.05)) ** (1.0 / self.k)

        # scipy weibull_min: c = k (shape), scale = lambda_w, loc = 0
        self._dist = stats.weibull_min(c=self.k, scale=self.lambda_w, loc=0.0)

    # ------------------------------------------------------------------
    def pdf(self, z: np.ndarray) -> np.ndarray:
        """Weibull PDF f(z; k, λ_w)."""
        return self._dist.pdf(np.asarray(z, dtype=np.float64))

    def cdf(self, z: np.ndarray) -> np.ndarray:
        """Weibull CDF F(z; k, λ_w) = 1 − exp(−(z/λ_w)^k)."""
        return self._dist.cdf(np.asarray(z, dtype=np.float64))

    def ppf(self, q: float) -> float:
        """Weibull quantile F^{-1}(q) = λ_w · (−ln(1−q))^{1/k}."""
        return float(self._dist.ppf(float(q)))

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw Weibull samples via ``rng.weibull(k, size) * lambda_w``."""
        return (rng.weibull(self.k, size=size) * self.lambda_w).astype(np.float64)

    def quadrature_weights(self, z_nodes: np.ndarray) -> np.ndarray:
        """Effective Lévy density ρ(z) normalised to the quadrature domain.

        Returns ``λ_ν · f(z) / C`` where
        ``C = F(z_nodes.max()) − F(z_nodes.min())`` is the CDF mass over
        the provided node range.  This ensures

        .. math::

            \\int_{z_{\\min}}^{z_{\\max}} \\rho(z)\\, dz = \\lambda_{\\nu}

        for any quadrature domain ``[z_nodes.min(), z_nodes.max()]``,
        enabling fair comparison with the baseline tempered-Pareto family.
        """
        z = np.asarray(z_nodes, dtype=np.float64)
        norm = self._dist.cdf(float(z.max())) - self._dist.cdf(float(z.min()))
        if norm <= 0.0:
            norm = 1.0   # fallback: avoids division by zero on degenerate input
        return self.lambda_nu * self._dist.pdf(z) / norm


# ---------------------------------------------------------------------------
# Factory and utility functions
# ---------------------------------------------------------------------------

def create_severity_family(
    family_name: str,
    params: dict,
    q95_target: float | None = None,
    lambda_nu: float | None = None,
) -> SeverityFamily:
    """Factory function for creating severity-family instances by name.

    Parameters
    ----------
    family_name : {"tempered_pareto", "lognormal", "weibull"}
        Name of the severity family (case-insensitive).
    params : dict
        Family-specific parameters:

        *  ``"tempered_pareto"``:  ``alpha``, ``z_min``, ``tau_J``,
           and optionally ``lambda_nu`` (falls back to the *lambda_nu*
           argument).
        *  ``"lognormal"``:  ``sigma_ln``.
        *  ``"weibull"``:  ``k``.

    q95_target : float, optional
        Target 95th percentile for calibration-matched families
        (``lognormal``, ``weibull``).  Ignored for ``tempered_pareto``.
    lambda_nu : float, optional
        Total baseline jump intensity, shared across families for fair
        comparison.  Required for ``lognormal`` and ``weibull``; for
        ``tempered_pareto`` this overrides ``params.get('lambda_nu')``.

    Returns
    -------
    SeverityFamily
        A fully initialised severity-family instance.

    Raises
    ------
    ValueError
        If *family_name* is not recognised or required parameters are missing.

    Examples
    --------
    >>> fam = create_severity_family(
    ...     "tempered_pareto",
    ...     {"alpha": 1.71, "z_min": 0.05, "tau_J": 0.10, "lambda_nu": 0.30},
    ... )
    """
    name = family_name.lower().replace("-", "_")

    if name == "tempered_pareto":
        lnu = params.get("lambda_nu", lambda_nu)
        if lnu is None:
            raise ValueError(
                "lambda_nu must be supplied either in params or as a keyword argument."
            )
        return TemperedParetoFamily(
            alpha=params["alpha"],
            z_min=params["z_min"],
            tau_J=params["tau_J"],
            lambda_nu=lnu,
        )

    if name == "lognormal":
        if q95_target is None or lambda_nu is None:
            raise ValueError(
                "q95_target and lambda_nu are required for LognormalFamily."
            )
        return LognormalFamily(
            sigma_ln=params["sigma_ln"],
            q95_target=q95_target,
            lambda_nu=lambda_nu,
        )

    if name == "weibull":
        if q95_target is None or lambda_nu is None:
            raise ValueError(
                "q95_target and lambda_nu are required for WeibullFamily."
            )
        return WeibullFamily(
            k=params["k"],
            q95_target=q95_target,
            lambda_nu=lambda_nu,
        )

    raise ValueError(
        f"Unknown severity family {family_name!r}. "
        "Choose from: 'tempered_pareto', 'lognormal', 'weibull'."
    )


def match_q95(
    baseline_family: SeverityFamily,
    z_max: float = 200.0,
    n_points: int = 10_000,
) -> float:
    """Compute the 95th percentile of *baseline_family* numerically.

    Builds a fine evaluation grid on ``[z_min, z_max]``, evaluates the
    effective density ρ(z) = ``baseline_family.quadrature_weights(z)``,
    constructs the normalised CDF via the trapezoidal rule, and locates the
    0.95 quantile by linear interpolation.

    This function is used to calibrate alternative families
    (:class:`LognormalFamily`, :class:`WeibullFamily`) so that they match
    the baseline conditional claim-size distribution at the 95th percentile.

    Parameters
    ----------
    baseline_family : SeverityFamily
        The reference distribution (typically a :class:`TemperedParetoFamily`).
    z_max : float, optional
        Upper limit of the evaluation grid (default 200).
    n_points : int, optional
        Number of grid points (default 10 000).

    Returns
    -------
    float
        The 95th percentile of the conditional mark distribution.
    """
    z_min = getattr(baseline_family, "z_min", 1e-6)
    z_grid = np.linspace(float(z_min), float(z_max), int(n_points))

    dens = baseline_family.quadrature_weights(z_grid)

    # Normalised CDF via cumulative trapezoid
    cum = np.concatenate(
        [[0.0], integrate.cumulative_trapezoid(dens, z_grid)]
    )
    total = cum[-1]
    if total <= 0.0:
        raise ValueError(
            "Total density mass is non-positive; check z_min and z_max."
        )
    cdf = cum / total

    # Linear interpolation to locate the 0.95 quantile
    idx = int(np.searchsorted(cdf, 0.95))
    idx = min(max(idx, 1), len(z_grid) - 1)

    z0, z1 = z_grid[idx - 1], z_grid[idx]
    c0, c1 = cdf[idx - 1], cdf[idx]

    if c1 == c0:
        return float(z0)
    return float(z0 + (0.95 - c0) / (c1 - c0) * (z1 - z0))
