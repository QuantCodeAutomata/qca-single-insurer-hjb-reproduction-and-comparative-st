"""Shared pytest fixtures for all test modules."""

import sys
import os

import numpy as np
import pytest

# Make src/ importable from tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from params import BaselineParams, BenchmarkParams, MFGParams, GridParams


@pytest.fixture(scope='session')
def baseline_p() -> BaselineParams:
    """Original Table 1 baseline calibration."""
    return BaselineParams()


@pytest.fixture(scope='session')
def benchmark_p() -> BenchmarkParams:
    """Section 7.3 adjusted benchmark calibration."""
    return BenchmarkParams()


@pytest.fixture(scope='session')
def mfg_p() -> MFGParams:
    """MFG calibration with coupling coefficients."""
    return MFGParams()


@pytest.fixture(scope='session')
def fast_gp() -> GridParams:
    """Coarse grid for fast unit tests."""
    return GridParams.fast()


@pytest.fixture(scope='session')
def medium_gp() -> GridParams:
    """Medium grid for integration tests."""
    return GridParams.medium()


@pytest.fixture(scope='session')
def fast_grid(benchmark_p):
    """Returns (x_arr, y_arr, t_arr, gp) on fast preset."""
    from grids import make_grid
    return make_grid(benchmark_p, mode='FAST')


@pytest.fixture(scope='session')
def fast_quadrature(benchmark_p, fast_grid):
    """Quadrature (z_nodes, w_levy) on fast grid."""
    from levy import build_jump_quadrature
    _, _, _, gp = fast_grid
    return build_jump_quadrature(benchmark_p, gp)


@pytest.fixture(scope='session')
def fast_A1(benchmark_p, fast_quadrature):
    """A_1 = ∫ z ν(dz) computed from fast quadrature."""
    from levy import compute_A_p
    z_nodes, w_levy = fast_quadrature
    return compute_A_p(z_nodes, w_levy, p_order=1)
